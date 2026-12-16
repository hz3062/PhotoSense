"""Shared technical-quality regression for both modes. All severity values are 0..1."""

import os

import numpy as np
import torch
from PIL import Image, ImageOps
from torch import nn
from torchvision.models import resnet18

from resources import fetch

torch.set_num_threads(min(4, os.cpu_count() or 1))
SIZE = 224
DEFECTS = (
    "Defocus blur",
    "Motion blur",
    "Underexposure",
    "Overexposure",
    "Noise",
    "Low contrast",
)
CATEGORIES = (
    "Landscape",
    "People",
    "Documents",
    "Food",
    "Animals",
    "Architecture",
    "Sports",
)
WEIGHTS = {
    "Landscape": (0.8, 1, 0.7, 1, 0.8, 0.8),
    "People": (1, 1, 0.9, 0.9, 0.7, 0.6),
    "Documents": (1, 1, 0.8, 0.8, 0.8, 1),
    "Food": (0.9, 0.9, 1, 0.9, 0.6, 0.9),
    "Animals": (1, 1, 0.8, 0.8, 0.7, 0.7),
    "Architecture": (1, 1, 0.7, 0.9, 0.7, 0.9),
    "Sports": (0.95, 1, 0.85, 0.85, 0.65, 0.75),
    "General": (1, 1, 1, 1, 1, 1),
}


def rgb(image):
    image = ImageOps.exif_transpose(image)
    if "A" in image.getbands() or "transparency" in image.info:
        layer = image.convert("RGBA")
        bg = Image.new("RGB", image.size, "white")
        bg.paste(layer, mask=layer.getchannel("A"))
        return bg
    return image.convert("RGB")


def resize(image):
    return np.asarray(
        image.resize((SIZE, SIZE), Image.Resampling.LANCZOS), dtype=np.uint8
    )


def statistics(x):
    """Photometric and directional detail cues, one vector per RGB tensor."""
    gray = 0.299 * x[:, 0] + 0.587 * x[:, 1] + 0.114 * x[:, 2]
    flat = gray.flatten(1)
    stats = [
        x.mean((2, 3)),
        x.std((2, 3)),
        flat.mean(1, True),
        flat.std(1, keepdim=True),
    ]
    for t in (0.01, 0.05, 0.15, 0.30, 0.5, 0.7, 0.85, 0.95, 0.99):
        stats.append((flat < t).float().mean(1, True))
    for t in (0.01, 0.99):
        stats.append((x < t).float().mean((2, 3)))
    # Compare vertical, horizontal and diagonal responses at two scales.
    for d in (1, 3):
        mid = gray[:, d:-d, d:-d]
        neighbors = [
            gray[:, d:-d, 2 * d :],
            gray[:, 2 * d :, d:-d],
            gray[:, 2 * d :, 2 * d :],
            gray[:, 2 * d :, : -2 * d],
        ]
        edges = torch.stack([(mid - y).abs().mean((1, 2)) for y in neighbors], 1)
        stats.extend([edges, edges.amin(1, True) / (edges.amax(1, True) + 1e-6)])
        lap = (
            4 * mid
            - neighbors[0]
            - neighbors[1]
            - gray[:, d:-d, : -2 * d]
            - gray[:, : -2 * d, d:-d]
        ).abs()
        stats += [lap.mean((1, 2))[:, None], lap.std((1, 2))[:, None]]
    return torch.cat(stats, 1)


class Encoder(nn.Module):
    """Frozen ImageNet ResNet18 stem and first two residual stages."""

    def __init__(self):
        super().__init__()
        base = resnet18(weights=None)
        base.load_state_dict(
            torch.load(fetch("rn.pth"), map_location="cpu", weights_only=True)
        )
        self.first = nn.Sequential(
            base.conv1, base.bn1, base.relu, base.maxpool, base.layer1
        )
        self.second = base.layer2
        self.register_buffer(
            "mean", torch.tensor([0.485, 0.456, 0.406])[None, :, None, None]
        )
        self.register_buffer(
            "std", torch.tensor([0.229, 0.224, 0.225])[None, :, None, None]
        )
        self.requires_grad_(False).eval()

    @torch.no_grad()
    def forward(self, arrays):
        x = (
            torch.as_tensor(np.stack(arrays), device=self.mean.device)
            .permute(0, 3, 1, 2)
            .float()
            / 255.0
        )
        hand = statistics(x)
        a = self.first((x - self.mean) / self.std)
        b = self.second(a)
        return torch.cat(
            [hand, a.mean((2, 3)), a.std((2, 3)), b.mean((2, 3)), b.std((2, 3))], 1
        ).cpu()


def regressor(n):
    return nn.Sequential(
        nn.Linear(n, 128),
        nn.ReLU(),
        nn.Dropout(0.12),
        nn.Linear(128, 64),
        nn.ReLU(),
        nn.Linear(64, 6),
        nn.Sigmoid(),
    )


def predict(features, checkpoint):
    n = len(checkpoint["mu"])
    model = regressor(n)
    model.load_state_dict(checkpoint["state"])
    model.eval()
    with torch.no_grad():
        return model(
            ((features[:, :n] - checkpoint["mu"]) / checkpoint["sd"]).clamp(-6, 6)
        )


def score(severities, category="General"):
    p = np.asarray(severities) * np.asarray(WEIGHTS[category])
    return round(100 * (1 - 0.7 * p.max() - 0.3 * p.mean()))


def assessment(severities, category):
    penalty = np.asarray(severities) * np.asarray(WEIGHTS[category])
    idx = int(penalty.argmax())
    if penalty[idx] < 0.22:
        return (
            "No strong issue",
            "Check the full-size subject before keeping it. Small details may be lost in a preview.",
        )
    tips = [
        "Refocus on the subject and check the sharpest detail at full size.",
        "Try a faster shutter or brace the camera before taking another shot.",
        "Add light or lift the shadows slightly, then check for noise.",
        "Lower exposure and check the brightest areas for lost detail.",
        "Try more light and a lower ISO, or apply mild noise reduction.",
        "Adjust the black and white points gently to restore separation.",
    ]
    specific = {
        "Landscape": "Check sky detail and decide whether the shadows are intentional.",
        "People": "Check the eyes first. A soft background can be intentional.",
        "Documents": "Zoom in on small letters. Keep the camera parallel to the page and avoid glare.",
        "Food": "Look for texture on the main dish. Diffuse side light can help.",
        "Animals": "Check the eyes and fur. Try burst mode for moving subjects.",
        "Architecture": "Check lines and fine edges at full size.",
        "Sports": "Check the player and the disc or ball. Background motion may be intentional.",
        "General": "Check the main subject at full size.",
    }
    return DEFECTS[idx], tips[idx] + " " + specific[category]

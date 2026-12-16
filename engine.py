"""Inference shared by the local web app and the real-photo benchmark."""

from pathlib import Path

import torch
from torch.nn.functional import normalize
from torchvision.transforms import (
    CenterCrop,
    Compose,
    InterpolationMode,
    Normalize,
    Resize,
    ToTensor,
)

from quality import CATEGORIES, DEFECTS, Encoder, assessment, regressor, resize, score
from resources import ROOT, clip_assets

PROMPTS = [
    "a nature photograph of a landscape, mountain, beach or forest",
    "a portrait, selfie or group photo of people",
    "a page of text, a document, a receipt or a screenshot of writing",
    "a photograph of food, a meal or a drink",
    "a photograph of an animal, a pet, bird or wildlife",
    "architecture, a street, a building or the interior of a room",
    "an action photo of athletes playing a sport",
]


class Content:
    def __init__(self, device):
        from transformers import CLIPModel, CLIPTokenizer

        self.device = device
        path = clip_assets()
        self.model = (
            CLIPModel.from_pretrained(path, local_files_only=True).eval().to(device)
        )
        tokenizer = CLIPTokenizer.from_pretrained(path, local_files_only=True)
        tokens = tokenizer(PROMPTS, padding=True, return_tensors="pt").to(device)
        with torch.inference_mode():
            self.text = normalize(self.model.get_text_features(**tokens))
        self.prep = Compose(
            [
                Resize(224, interpolation=InterpolationMode.BICUBIC),
                CenterCrop(224),
                ToTensor(),
                Normalize(
                    [0.48145466, 0.4578275, 0.40821073],
                    [0.26862954, 0.26130258, 0.27577711],
                ),
            ]
        )

    @torch.inference_mode()
    def describe(self, images):
        # Center crop before scaling to avoid allocating large panoramas.
        inp = torch.stack([self.prep(CenterCrop(min(im.size))(im)) for im in images])
        vectors = normalize(
            self.model.get_image_features(pixel_values=inp.to(self.device))
        )
        probs = (
            (self.model.logit_scale.exp() * (vectors @ self.text.T)).softmax(1).cpu()
        )
        return [
            (CATEGORIES[int(v.argmax())], float(v.max())) for v in probs
        ], vectors.cpu()


class Analyzer:
    def __init__(self, content=True, weights=None, device="cpu", calibrated=True):
        path = Path(weights or ROOT / "weights" / "fusion.pt")
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        self.mu, self.sd = ckpt["mu"], ckpt["sd"]
        self.encoder = Encoder().to(device)
        self.head = regressor(len(self.mu))
        self.head.load_state_dict(ckpt["state"])
        self.head.eval()
        self.content = Content(device) if content else None
        aux = path.with_name("opinion.pt")
        self.rating = None
        if content and calibrated and aux.exists():
            self.rating = torch.load(aux, map_location="cpu", weights_only=True)

    @torch.inference_mode()
    def analyze(self, images):
        features = self.encoder([resize(im) for im in images])
        x = (features[:, : len(self.mu)] - self.mu) / self.sd
        severity = self.head(x.clamp(-6, 6)).tolist()
        if self.content:
            classes, vectors = self.content.describe(images)
        else:
            classes = [("General", None)] * len(images)
        ratings = [None] * len(images)
        if self.rating:
            params = self.rating
            raw = torch.cat((features, vectors), 1)
            z = ((raw - params["mu"]) / params["sd"]).clamp(-6, 6)
            ratings = (params["center"] + z @ params["w"]).clamp(1, 5).tolist()
        results = []
        for im, (category, relative), values, rating in zip(
            images, classes, severity, ratings
        ):
            issue, advice = assessment(values, category)
            tech = score(values, category)
            combined = (
                tech if rating is None else round(0.3 * tech + 0.7 * 25 * (rating - 1))
            )
            results.append(
                dict(
                    category=category,
                    relative=relative,
                    score=combined,
                    technical=tech,
                    opinion=rating,
                    scores=dict(zip(DEFECTS, values)),
                    issue=issue,
                    advice=advice,
                    width=im.width,
                    height=im.height,
                )
            )
        return results

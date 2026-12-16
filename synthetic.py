"""Generate degradation coefficients after resizing, prior to CNN normalization."""

import numpy as np
from PIL import Image, ImageFilter

from quality import resize, rgb


def distort(original, labels, rng):
    blur, motion, dark, bright, noise, fade = labels
    a = original
    if blur:
        a = np.asarray(
            Image.fromarray(a).filter(ImageFilter.GaussianBlur(float(0.35 + 4 * blur)))
        )
    if motion:
        dy, dx = [(0, 1), (1, 0), (1, 1), (1, -1)][rng.integers(4)]
        radius = int(round(1 + 9 * motion))
        pad = np.pad(a, ((radius, radius), (radius, radius), (0, 0)), mode="reflect")
        h, w = a.shape[:2]
        total = np.zeros_like(a, dtype=np.float32)
        for d in range(-radius, radius + 1):
            y, x = radius + d * dy, radius + d * dx
            total += pad[y : y + h, x : x + w]
        a = total / (2 * radius + 1)
    a = a.astype(np.float32)
    if dark:
        a *= 1 - 0.88 * dark
    if bright:
        a *= 1 + 1.8 * bright
    if fade:
        a = 127.5 + (a - 127.5) * (1 - 0.92 * fade)
    if noise:
        a += rng.standard_normal(a.shape, dtype=np.float32) * (noise * 52)
    return a.round().clip(0, 255).astype(np.uint8)


def variants(path, seed, rounds=1):
    with Image.open(path) as photo:
        base = resize(rgb(photo))
    rng = np.random.default_rng(seed)
    pairs = [(2, 4), (1, 2), (0, 5), (3, 5), (1, 4), (0, 2), (2, 5), (3, 4)]
    for r in range(rounds):
        targets = [(), (0,), (1,), (2,), (3,), (4,), (5,)]
        targets.extend(pairs[i] for i in rng.choice(len(pairs), 2, replace=False))
        for indices in targets:
            label = np.zeros(6, dtype=np.float32)
            for i in indices:
                label[i] = rng.uniform(0.16, 1)
            yield distort(base, label, rng), label

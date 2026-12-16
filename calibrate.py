"""Learn an independent linear predictor of human opinion from fixed image features."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from scipy.stats import spearmanr

from engine import Analyzer
from quality import resize, rgb, score
from resources import ROOT


def collect(folder, device, output, weights):
    with (folder / "scores.csv").open() as f:
        rows = list(csv.DictReader(f))[
            250:2250
        ]  # untouched by the initial 250-photo pilot
    if len(rows) != 2000 or len({r["image_name"] for r in rows}) < 2000:
        raise ValueError("First run python fetch_koniq.py --count 2250")
    model = Analyzer(device=device, calibrated=False, weights=weights)
    xs, labels = [], []
    for i in range(0, len(rows), 8):
        batch = rows[i : i + 8]
        images = []
        for r in batch:
            with Image.open(folder / Path(r["image_name"]).name) as im:
                images.append(rgb(im))
        features = model.encoder([resize(im) for im in images])
        classes, vectors = model.content.describe(images)
        xs.append(torch.cat([features, vectors], 1))
        labels.extend(c for c, _ in classes)
        if i % 200 == 0:
            print(i, "encoded", flush=True)
    x = torch.cat(xs)
    with torch.no_grad():
        sev = model.head(
            ((x[:, : len(model.mu)] - model.mu) / model.sd).clamp(-6, 6)
        ).tolist()
    base = [score(values, c) for values, c in zip(sev, labels)]
    plain = [score(values) for values in sev]
    y = torch.tensor([float(row["MOS"]) for row in rows])
    files = [r["image_name"] for r in rows]
    return x, y, files, base, plain, labels


def correlation(x, y):
    return float(spearmanr(x, y).statistic)


def run(folder, device, output, weights):
    output.mkdir(exist_ok=True, parents=True)
    x, y, files, base, plain, labels = collect(folder, device, output, weights)
    tr = slice(0, 1500)
    val = slice(1500, 1750)
    test = slice(1750, 2000)
    center = y[tr].mean()
    mu = x[tr].mean(0)
    sd = x[tr].std(0).clamp_min(1e-6)
    z = ((x - mu) / sd).clamp(-6, 6)
    cov = z[tr].T @ z[tr]
    b = z[tr].T @ (y[tr] - center)
    candidates = {}
    for alpha in [10, 100, 500, 2000, 10000]:
        w = torch.linalg.solve(cov + alpha * torch.eye(len(mu)), b)
        err = float(torch.mean((center + z[val] @ w - y[val]) ** 2))
        candidates[alpha] = (err, w)
    alpha = min(candidates, key=lambda a: candidates[a][0])
    w = candidates[alpha][1]
    torch.save(dict(mu=mu, sd=sd, w=w, center=center), output / "opinion.pt")
    opinions = (center + z @ w).clamp(1, 5).numpy()
    combined = np.rint(0.3 * np.array(base) + 0.7 * 25 * (opinions - 1)).astype(int)
    ys = y.numpy()
    report = dict(
        train=1500,
        validation=250,
        test=250,
        alpha=alpha,
        validation_mse={a: v[0] for a, v in candidates.items()},
        test_mos_mae=float(np.abs(opinions[test] - ys[test]).mean()),
        mean_MOS=float(ys[test].mean()),
    )
    for name, values in [
        ("uniform", plain),
        ("content_weighted", base),
        ("opinion", opinions),
        ("combined", combined),
    ]:
        report[name + "_spearman"] = correlation(ys[test], values[test])
    report["thresholds"] = {}
    for t in (60, 70, 75, 80, 85, 90):
        keep = combined[test] >= t
        report["thresholds"][t] = {
            "kept": int(keep.sum()),
            "mean_MOS": float(ys[test][keep].mean()) if keep.any() else None,
        }
    with (output / "calibration_split.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["filename", "split"])
        for i, file in enumerate(files):
            writer.writerow(
                [file, "train" if i < 1500 else "validation" if i < 1750 else "test"]
            )
    with (output / "rating_test.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "filename",
                "category",
                "human_rating",
                "uniform",
                "content_weighted",
                "pred_rating",
                "combined",
            ]
        )
        writer.writerows(
            zip(
                files[test],
                labels[test],
                ys[test],
                plain[test],
                base[test],
                opinions[test],
                combined[test],
            )
        )
    (output / "calibration.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--folder", type=Path, default=ROOT / "cache" / "koniq")
    p.add_argument("--out", type=Path, default=ROOT / "run")
    p.add_argument("--device", default="cpu")
    p.add_argument("--weights", default=None)
    a = p.parse_args()
    run(a.folder, a.device, a.out, a.weights)

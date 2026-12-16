"""Compare fixed PhotoSense scores with mean opinion scores, without fitting weights."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.stats import spearmanr

from engine import Analyzer
from quality import rgb, score
from resources import ROOT


def evaluate(folder, output, weights, device):
    with (folder / "scores.csv").open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))[:250]
    model = Analyzer(weights=weights, device=device, calibrated=False)
    records = []
    for start in range(0, len(rows), 8):
        batch = rows[start : start + 8]
        images = []
        for row in batch:
            with Image.open(folder / Path(row["image_name"]).name) as im:
                images.append(rgb(im))
        for row, result in zip(batch, model.analyze(images)):
            uniform = score(list(result["scores"].values()), "General")
            records.append(
                (
                    row["image_name"],
                    float(row["MOS"]),
                    result["category"],
                    uniform,
                    result["score"],
                )
            )
    output.mkdir(exist_ok=True, parents=True)
    with (output / "real_predictions.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "filename",
                "human_MOS",
                "predicted_content",
                "uniform_score",
                "weighted_score",
            ]
        )
        w.writerows(records)
    mos = np.array([r[1] for r in records])
    report = {"count": len(records), "mean_MOS": float(mos.mean())}
    for col, name in ((3, "uniform"), (4, "content_weighted")):
        q = np.array([r[col] for r in records])
        report[name] = {"spearman": float(spearmanr(mos, q).statistic)}
        for t in (60, 75, 85, 90):
            keep = q >= t
            report[name][str(t)] = {
                "kept": int(keep.sum()),
                "mean_MOS": float(mos[keep].mean()) if keep.any() else None,
            }
    print(json.dumps(report, indent=2))
    (output / "real_metrics.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--folder", type=Path, default=ROOT / "cache" / "koniq")
    p.add_argument("--out", type=Path, default=ROOT / "run")
    p.add_argument("--weights", default=None)
    p.add_argument("--device", default="cpu")
    a = p.parse_args()
    evaluate(a.folder, a.out, a.weights, a.device)

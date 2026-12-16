"""Fit two regression heads, select checkpoints on validation, evaluate fixed models."""

import argparse
import copy
import csv
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch

from quality import DEFECTS, Encoder, predict, regressor, statistics
from resources import ROOT, photos
from synthetic import variants


def extract(paths, encoder, seed, rounds, batch):
    images, features, labels = [], [], []
    for index, p in enumerate(paths):
        for image, y in variants(p, seed + index, rounds):
            images.append(image)
            labels.append(y)
            if len(images) >= batch:
                features.append(encoder(images))
                images = []
        if (index + 1) % 50 == 0:
            print(f"  {index + 1}/{len(paths)} originals", flush=True)
    if images:
        features.append(encoder(images))
    return torch.cat(features), torch.from_numpy(np.stack(labels))


def loss(pred, y):
    # Upweight actual defects to counter sparse labels.
    return ((pred - y).square() * (1 + 3 * (y > 0))).mean()


def fit(train, val, n, epochs, seed):
    torch.manual_seed(seed)
    x, y = train
    v, t = val
    mu = x[:, :n].mean(0)
    sd = x[:, :n].std(0).clamp_min(1e-5)
    x = ((x[:, :n] - mu) / sd).clamp(-6, 6)
    v = ((v[:, :n] - mu) / sd).clamp(-6, 6)
    model = regressor(n)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002)
    best = float("inf")
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        for ids in torch.randperm(len(x)).split(128):
            optimizer.zero_grad()
            err = loss(model(x[ids]), y[ids])
            err.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            tr = loss(model(x), y).item()
            valid = loss(model(v), t).item()
        history.append((epoch, tr, valid))
        if valid < best:
            best = valid
            ckpt = {
                "mu": mu,
                "sd": sd,
                "state": copy.deepcopy(model.state_dict()),
                "epoch": epoch,
            }
    return ckpt, history


def evaluate(pred, y):
    e = (pred - y).abs()
    positive = y > 0
    count = positive.sum(1)
    single = count == 1
    clean = count == 0
    strong = y.max(1).values >= 0.6
    return {
        "mae": e.mean().item(),
        "positive_mae": e[positive].mean().item(),
        "mixed_positive_mae": e[(count == 2)[:, None] & positive].mean().item(),
        "single_dominant_accuracy": (pred[single].argmax(1) == y[single].argmax(1))
        .float()
        .mean()
        .item(),
        "unmodified_flag_rate_at_0.30": (pred[clean].amax(1) >= 0.30)
        .float()
        .mean()
        .item(),
        "strong_detection_rate_at_0.30": (pred[strong].amax(1) >= 0.30)
        .float()
        .mean()
        .item(),
        "per_defect_positive_mae": {
            name: e[positive[:, i], i].mean().item() for i, name in enumerate(DEFECTS)
        },
    }


def run(args):
    folder = photos()
    target = Path(args.out)
    target.mkdir(exist_ok=True, parents=True)
    paths = {s: sorted((folder / s).glob("*.jpg")) for s in ["train", "val", "test"]}
    hashes = set()
    with (target / "manifest.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["split", "filename", "sha256", "variant_seed", "rounds"])
        for i, (s, files) in enumerate(paths.items()):
            for j, path in enumerate(files):
                h = hashlib.sha256(path.read_bytes()).hexdigest()
                if h in hashes:
                    raise ValueError("Duplicate source detected: " + path.name)
                hashes.add(h)
                w.writerow(
                    [
                        s,
                        path.name,
                        h,
                        args.seed + i * 10000 + j,
                        args.rounds if s == "train" else 1,
                    ]
                )
    encoder = Encoder().to(args.device)

    def split(s, i):
        print("Encoding", s, flush=True)
        return extract(
            paths[s],
            encoder,
            args.seed + i * 10000,
            args.rounds if s == "train" else 1,
            args.batch,
        )

    train = split("train", 0)
    val = split("val", 1)
    hand_size = statistics(torch.zeros(1, 3, 16, 16)).shape[1]
    models = {}
    with (target / "history.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "epoch", "train_weighted_mse", "val_weighted_mse"])
        for name, n in [("statistics", hand_size), ("fusion", train[0].shape[1])]:
            ckpt, history = fit(train, val, n, args.epochs, args.seed)
            print(name, "best validation epoch", ckpt["epoch"], flush=True)
            models[name] = ckpt
            torch.save(ckpt, target / (name + ".pt"))
            w.writerows([[name, *row] for row in history])
    # No model or threshold tuning on the held-out data.
    x, y = split("test", 2)
    stats = {
        "seed": args.seed,
        "rounds": args.rounds,
        "epochs": args.epochs,
        "counts": {"train": len(train[1]), "val": len(val[1]), "test": len(y)},
        "zero": evaluate(torch.zeros_like(y), y),
    }
    with (target / "predictions.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "model",
                "file",
                "variant",
                *["true " + s for s in DEFECTS],
                *["pred " + s for s in DEFECTS],
            ]
        )
        for name, ckpt in models.items():
            pred = predict(x, ckpt)
            stats[name] = evaluate(pred, y)
            stats[name]["epoch"] = ckpt["epoch"]
            for i, (truth, est) in enumerate(zip(y.tolist(), pred.tolist())):
                w.writerow([name, paths["test"][i // 9].name, i % 9, *truth, *est])
    (target / "metrics.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--seed", type=int, default=4995)
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default=str(ROOT / "run"))
    args = ap.parse_args()
    start = time.perf_counter()
    run(args)
    print(f"{time.perf_counter() - start:.1f} s")

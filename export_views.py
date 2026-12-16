"""Materialize the 8,100 training, validation and test views if desired."""

import argparse
import csv
from PIL import Image
from resources import ROOT, photos
from synthetic import variants
from quality import DEFECTS


def export(out, limit):
    base = photos()
    out.mkdir(exist_ok=True, parents=True)
    with (ROOT / "weights" / "manifest.csv").open() as f:
        sources = list(csv.DictReader(f))
    with (out / "labels.csv").open("w", newline="") as f:
        write = csv.writer(f)
        write.writerow(["relative_path", "source", "split", *DEFECTS])
        count = 0
        for row in sources[:limit]:
            split = row["split"]
            image = base / split / row["filename"]
            (out / split).mkdir(exist_ok=True)
            for idx, (x, y) in enumerate(
                variants(image, int(row["variant_seed"]), int(row["rounds"]))
            ):
                name = f"{split}/{image.stem}-{idx:02d}.png"
                Image.fromarray(x).save(out / name, compress_level=1)
                write.writerow([name, image.name, split, *y.tolist()])
                count += 1
    print(f"{count} derived images exported to {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional maximum number of original photos",
    )
    args = parser.parse_args()
    export(ROOT / "run" / "views", args.limit)

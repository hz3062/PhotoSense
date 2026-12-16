"""Fetch rated photos for the pilot, model fitting, validation, and evaluation.

Hosu, Lin, Sziranyi & Saupe. KonIQ-10k. IEEE TIP 29 (2020), 4041–4056.
https://doi.org/10.1109/TIP.2020.2967829
https://database.mmsp-kn.de/koniq-10k-database.html
Mirror: https://huggingface.co/datasets/chaofengc/IQA-PyTorch-Datasets
Cite the source and keep the downloaded images out of the public repository.

Select the first N rated JPEGs in archive order at 512x384. This is not the official
test split. Use the original 1–5 MOS column rather than normalized MOS_zscore.
"""

import argparse
import csv
import io
import re
import tarfile
from hashlib import sha256
from pathlib import Path
from urllib.request import urlopen

REVISION = "f97c4f5dbdbdea7039bc9b80db808313347b1bef"
URL = (
    "https://huggingface.co/datasets/chaofengc/IQA-PyTorch-Datasets/resolve/"
    + REVISION
    + "/koniq10k.tgz"
)
DEFAULT = Path(__file__).resolve().parent / "cache" / "koniq"
IMAGES_SHA = "bb208c32f3faba6cdba07a54627970d9dd9e8131f714f5a336b6b6c1922053f3"
SCORES_SHA = "f30e2bfa46317ccd0867c28d26328df4fdade5afd9303702a516e07b46d31137"


def fetch(out=DEFAULT, count=2250):
    if not 1 <= count <= 10073:
        raise ValueError("Count must be between 1 and 10,073.")
    folder = Path(out)
    folder.mkdir(parents=True, exist_ok=True)
    rows = {}
    scores = {}
    digest = sha256()
    print(f"Streaming {count} KonIQ-10k photos from the archive prefix...", flush=True)
    with (
        urlopen(URL, timeout=120) as response,
        tarfile.open(fileobj=response, mode="r|gz", bufsize=262144) as archive,
    ):
        for info in archive:
            if not info.isfile() or info.size > 10_000_000:
                continue
            if info.name == "koniq10k/koniq10k_scores_and_distributions.csv":
                source = io.StringIO(
                    archive.extractfile(info).read().decode("utf-8-sig")
                )
                scores = {
                    row["image_name"]: row["MOS"] for row in csv.DictReader(source)
                }
                continue
            match = re.fullmatch(r"koniq10k/512x384/([0-9]+\.jpg)", info.name)
            if not match:
                continue
            name = match.group(1)
            if not scores:
                raise ValueError("Ratings table must precede the image files.")
            # This mirror also has extra images with no published rating.
            if name not in scores:
                continue
            if not 1 <= float(scores[name]) <= 5:
                raise ValueError(f"Unexpected or missing rating for {name}")
            content = archive.extractfile(info).read()
            if not content.startswith(b"\xff\xd8"):
                raise ValueError(f"Unexpected image format for {name}")
            digest.update(content)
            target = folder / name
            if target.exists():
                if target.read_bytes() != content:
                    raise FileExistsError(
                        f"Existing file differs: {target}. Choose another --out."
                    )
            else:
                target.write_bytes(content)
            rows[name] = scores[name]
            if len(rows) == count:
                break
    if len(rows) != count:
        raise ValueError("Incomplete KonIQ sample. Check the archive layout.")
    output = io.StringIO(newline="")
    writer = csv.writer(output)
    writer.writerow(("image_name", "MOS"))
    writer.writerows(rows.items())
    data = output.getvalue().encode("utf-8")
    if count == 250 and (
        digest.hexdigest() != IMAGES_SHA or sha256(data).hexdigest() != SCORES_SHA
    ):
        raise ValueError(
            "Default sample checksum mismatch. Check the source and archive order."
        )
    if count == 2250 and (
        digest.hexdigest() != "6e656b00d80ca4cfc3ec33c44f60ea629c34c09169ab0d070a5e9dbb37b6d435"
        or sha256(data).hexdigest() != "59a84f3c33db9696469274db6244f3daa951f78829c5f67fd51eb602e020ca75"
    ):
        raise ValueError("Project sample checksum mismatch. Check archive order and revision.")
    path = folder / "scores.csv"
    path.write_bytes(data)
    print(f"Saved {count} photos and ratings in {folder}")
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out", type=Path, default=DEFAULT, help="Destination (default cache/koniq)"
    )
    parser.add_argument(
        "--count", type=int, default=2250, help="First N images (default 2250)"
    )
    args = parser.parse_args()
    fetch(args.out, args.count)

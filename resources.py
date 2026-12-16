"""Download public assets into a local cache. No API keys or user data."""

import argparse
import shutil
import tarfile
import urllib.request
from hashlib import sha256
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / "cache"
CLIP = "https://huggingface.co/openai/clip-vit-base-patch32/resolve/main/"
BASE = "https://www2.eecs.berkeley.edu/Research/Projects/CS/vision/grouping/"
ASSETS = {
    "bsds.tgz": (
        BASE + "BSR/BSR_bsds500.tgz",
        "97e49d31764f3912f0c4122707d53062ac9e783ba0f095e447a4d53c1a41af8e",
    ),
    "rn.pth": (
        "https://download.pytorch.org/models/resnet18-f37072fd.pth",
        "f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec",
    ),
}
for name, digest in {
    "config.json": "b575ef3c36f2a057fa19e221650105052d61cc9c1a972ec15019c6261ec98770",
    "merges.txt": "f526393189112391ce6f9795d4695f704121ce452c3aad1f5335cc41337eba85",
    "pytorch_model.bin": "a63082132ba4f97a80bea76823f544493bffa8082296d62d71581a4feff1576f",
    "special_tokens_map.json": "f8c0d6c39aee3f8431078ef6646567b0aba7f2246e9c54b8b99d55c22b707cbf",
    "tokenizer_config.json": "34b7336e4bee12e0a9730eaf5189f582ef3c3eea5027f65730e5717256755aad",
    "vocab.json": "5047b556ce86ccaf6aa22b3ffccfc52d391ea4accdab9c2f2407da5b742d4363",
}.items():
    ASSETS["clip/" + name] = (CLIP + name, digest)


def valid(path, expected):
    if not path.is_file():
        return False
    h = sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest() == expected


def fetch(key):
    path = CACHE / key
    url, digest = ASSETS[key]
    if valid(path, digest):
        return path
    print("Downloading", key, flush=True)
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix(path.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "PhotoSense-study/1.0"})
    with urllib.request.urlopen(req, timeout=120) as src, tmp.open("wb") as dst:
        shutil.copyfileobj(src, dst, 1024 * 1024)
    if not valid(tmp, digest):
        raise ValueError(
            f"Unexpected checksum for {key}. Verify the source before replacing the pinned digest."
        )
    tmp.replace(path)
    return path


def photos():
    # Only copy the official photographic splits, never unpack arbitrary archive paths.
    out = CACHE / "bsds"
    counts = {"train": 200, "val": 100, "test": 200}
    with tarfile.open(fetch("bsds.tgz"), "r:gz") as archive:
        for m in archive:
            p = Path(m.name)
            if (
                not m.isfile()
                or p.parent.parent.as_posix() != "BSR/BSDS500/data/images"
                or p.parent.name not in counts
                or not p.stem.isdigit()
                or p.suffix != ".jpg"
            ):
                continue
            target = out / p.parent.name / p.name
            target.parent.mkdir(exist_ok=True, parents=True)
            target.write_bytes(archive.extractfile(m).read())
    for name, n in counts.items():
        if len(list((out / name).glob("*.jpg"))) != n:
            raise ValueError("Unexpected split size for " + name)
    print("BSDS500 ready:", counts)
    return out


def clip_assets():
    for key in ASSETS:
        if key.startswith("clip/"):
            fetch(key)
    return CACHE / "clip"


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--train", action="store_true", help="Also prepare the BSDS500 data"
    )
    parser.add_argument("--no-clip", action="store_true")
    args = parser.parse_args()
    fetch("rn.pth")
    if not args.no_clip:
        clip_assets()
    if args.train:
        photos()
    print("Resources verified.")

"""Small regression suite. The first run downloads the public models."""

import csv
import unittest
import zipfile
from io import BytesIO

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

from app import create_app
from engine import Analyzer
from quality import score
from resources import ROOT
from synthetic import distort


class Checks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(create_app(Analyzer()))
        tmp = BytesIO()
        arr = np.random.default_rng(12).integers(0, 256, (120, 180, 3), dtype=np.uint8)
        exif = Image.Exif()
        exif[274] = 6
        Image.fromarray(arr).save(tmp, format="JPEG", exif=exif)
        cls.image = tmp.getvalue()

    def test_range(self):
        self.assertEqual(score([0] * 6), 100)
        self.assertEqual(score([1] * 6), 0)
        self.assertGreater(score([0, 0.2, 0, 0, 0, 0]), score([0, 0.7, 0, 0, 0, 0]))

    def test_no_split_overlap(self):
        with (ROOT / "weights" / "manifest.csv").open() as f:
            data = list(csv.DictReader(f))
        self.assertEqual(len({r["sha256"] for r in data}), 500)
        with (ROOT / "weights" / "calibration_split.csv").open() as f:
            names = [r["filename"] for r in csv.DictReader(f)]
        self.assertEqual(len(set(names)), 2000)

    def test_identity(self):
        x = np.full((32, 32, 3), 43, dtype=np.uint8)
        self.assertTrue(
            np.array_equal(x, distort(x, np.zeros(6), np.random.default_rng(1)))
        )

    def test_data(self):
        def post():
            r = self.client.post(
                "/analyze", files={"file": ("example.jpg", self.image, "image/jpeg")}
            )
            self.assertEqual(r.status_code, 200)
            return r.json()

        r = post()
        self.assertEqual((r["width"], r["height"]), (120, 180))
        self.assertEqual(r["score"], post()["score"])
        self.assertEqual(r["score"], r["choices"][r["category"]]["score"])
        self.assertTrue(1 <= r["opinion"] <= 5)
        self.assertTrue(0 <= r["score"] <= 100)
        self.assertEqual(len(r["scores"]), 6)
        self.assertTrue(all(0 <= v <= 1 for v in r["scores"].values()))

    def test_bad_file(self):
        r = self.client.post(
            "/analyze", files={"file": ("bad.jpg", b"not an image", "image/jpeg")}
        )
        self.assertEqual(r.status_code, 422)

    def test_original_bytes(self):
        item = ("files", ("../../same.jpg", self.image, "image/jpeg"))
        r = self.client.post("/export", files=[item, item])
        self.assertEqual(r.status_code, 200)
        with zipfile.ZipFile(BytesIO(r.content)) as z:
            self.assertEqual(z.namelist(), ["001_same.jpg", "002_same.jpg"])
            for n in z.namelist():
                self.assertEqual(z.read(n), self.image)


if __name__ == "__main__":
    unittest.main()

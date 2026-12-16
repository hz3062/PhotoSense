"""Loopback-only browser UI. Run python app.py and open http://127.0.0.1:8765."""

import argparse
import re
import socket
import threading
import time
import urllib.request
import webbrowser
import errno
import zipfile
from base64 import b64encode
from io import BytesIO
from pathlib import Path
from tempfile import SpooledTemporaryFile
from threading import Lock

import uvicorn
from fastapi import FastAPI, HTTPException, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from PIL import Image
from starlette.middleware.trustedhost import TrustedHostMiddleware

from engine import Analyzer
from quality import CATEGORIES, DEFECTS, assessment, rgb, score
from resources import ROOT

MB = 1024**2
TYPES = {"JPEG": ".jpg", "PNG": ".png", "WEBP": ".webp"}


def validate(file):
    if file.size is None or file.size > 25 * MB:
        raise HTTPException(413, "Use files up to 25 MB each.")
    file.file.seek(0)
    im = Image.open(file.file, formats=list(TYPES))
    if im.width * im.height > 52_000_000:
        raise HTTPException(413, "This photo exceeds 52 megapixels.")
    return im


def chunks(f):
    try:
        while data := f.read(1024 * 1024):
            yield data
    finally:
        f.close()


def create_app(analyzer):
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    app.add_middleware(
        TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1", "testserver"]
    )
    lock = Lock()
    categories = [*CATEGORIES, "Other"] if analyzer.content else ["General"]

    @app.get("/")
    def home():
        return FileResponse(ROOT / "index.html", headers={"Cache-Control": "no-store"})

    @app.get("/info")
    def info():
        return dict(
            categories=categories,
            engine="ResNet18 + image statistics",
            defects=DEFECTS,
            content="CLIP ViT-B/32" if analyzer.content else "General only",
        )

    @app.post("/analyze")
    def analyze(file: UploadFile):
        with lock:
            try:
                im = rgb(validate(file))
            except (OSError, ValueError, SyntaxError, Image.DecompressionBombError):
                raise HTTPException(
                    422, "Cannot read this image. Use a valid JPEG, PNG or WebP."
                )
            result = analyzer.analyze([im])[0]
            result["choices"] = {}
            values = list(result["scores"].values())
            rating = result["opinion"]
            for category in categories:
                group = "General" if category == "Other" else category
                technical = score(values, group)
                issue, advice = assessment(values, group)
                total = (
                    technical
                    if rating is None
                    else round(0.3 * technical + 0.7 * 25 * (rating - 1))
                )
                result["choices"][category] = dict(
                    category=category,
                    technical=technical,
                    score=total,
                    issue=issue,
                    advice=advice,
                )
            im.thumbnail((1000, 800))
            data = BytesIO()
            im.save(data, "JPEG", quality=87, exif=b"")
            result["thumb"] = (
                "data:image/jpeg;base64," + b64encode(data.getvalue()).decode()
            )
            return result

    @app.post("/export")
    def export(files: list[UploadFile]):
        if len(files) > 100 or sum(f.size or 0 for f in files) > 250 * MB:
            raise HTTPException(413, "Limit the selection to 100 images and 250 MB.")
        temp = SpooledTemporaryFile(max_size=8 * MB, mode="w+b")
        try:
            with zipfile.ZipFile(temp, "w", compression=zipfile.ZIP_STORED) as archive:
                for i, f in enumerate(files, 1):
                    try:
                        kind = validate(f).format
                    except (
                        OSError,
                        ValueError,
                        SyntaxError,
                        Image.DecompressionBombError,
                    ):
                        raise HTTPException(
                            422, "Selection contains an unreadable photo."
                        )
                    stem = Path((f.filename or "photo").replace("\\", "/")).stem
                    safe = re.sub(r"[^\w .-]", "_", stem)[:96].strip(" .") or "photo"
                    f.file.seek(0)
                    archive.writestr(f"{i:03d}_{safe}{TYPES[kind]}", f.file.read())
            temp.seek(0)
        except BaseException:
            temp.close()
            raise
        return StreamingResponse(
            chunks(temp),
            media_type="application/zip",
            headers={"Content-Disposition": 'attachment; filename="PhotoSense.zip"'},
        )

    return app


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--no-clip",
        action="store_true",
        help="Quality only, all photos use General weights",
    )
    parser.add_argument("--weights", default=None, help="Path to a trained fusion.pt")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    parser.add_argument(
        "--open-browser", action="store_true", help="Launch the local UI once ready"
    )
    args = parser.parse_args()
    model = Analyzer(content=not args.no_clip, weights=args.weights, device=args.device)
    with socket.socket() as listener:
        try:
            listener.bind(("127.0.0.1", args.port))
        except OSError as exc:
            if exc.errno != errno.EADDRINUSE:
                raise
            print(f"Port {args.port} is in use. Choosing another local port.")
            listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
        url = f"http://127.0.0.1:{port}/"

        def announce():
            opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            for _ in range(180):
                try:
                    with opener.open(url + "info", timeout=1) as res:
                        if res.status == 200:
                            break
                except OSError:
                    pass
                time.sleep(0.2)
            else:
                print(
                    "Server did not answer the startup check. Check the output above."
                )
                return
            print(
                f"PhotoSense is ready. Open {url} and keep this Terminal window open.",
                flush=True,
            )
            if args.open_browser:
                webbrowser.open(url, new=2)

        threading.Thread(target=announce, daemon=True).start()
        config = uvicorn.Config(
            create_app(model), host="127.0.0.1", port=port, access_log=False
        )
        uvicorn.Server(config).run(sockets=[listener])

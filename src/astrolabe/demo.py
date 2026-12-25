"""The web side of the live demo: takes a photo, refuses what it should, and passes on the answer.

`answer` is any function from a photo to the dict of astrolabe.live, so the tests need no models.
"""

from __future__ import annotations

import base64
import io
import threading
import time
from collections import deque
from collections.abc import Callable

from fastapi import FastAPI, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, JSONResponse
from PIL import Image, ImageOps
from starlette.middleware.trustedhost import TrustedHostMiddleware

from .datasets import ROOT

BYTES, PIXELS, SMALLEST, SIDE = 12_000_000, 40_000_000, 64, 1600
FORMATS = ("JPEG", "PNG", "WEBP")
A_MINUTE, WAITING = 10, 3  # photos per visitor, and photos in line at once
PAGES = ROOT / "site"
HEADERS = {"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff", "Referrer-Policy": "no-referrer",
           "X-Frame-Options": "DENY",
           "Content-Security-Policy": "default-src 'none'; script-src 'self'; style-src 'self' 'unsafe-inline'; "
                                      "img-src 'self' data: blob:; connect-src 'self'; base-uri 'none'; form-action 'none'; "
                                      "frame-ancestors 'none'"}


def read_photo(data: bytes) -> Image.Image:
    """The photo, upright, at most SIDE pixels and without its hidden data. ValueError says what is wrong in plain words."""
    try:
        im = Image.open(io.BytesIO(data), formats=FORMATS)
    except Image.DecompressionBombError:
        raise ValueError("That photo has too many pixels.") from None
    except Exception:
        raise ValueError("That file isn't a JPEG, PNG or WebP photo.") from None
    if im.width * im.height > PIXELS:  # checked before the pixels are unpacked
        raise ValueError("That photo has too many pixels.")
    if min(im.size) < SMALLEST:
        raise ValueError("That photo is too small to read.")
    if max(im.size) > 8 * min(im.size):
        raise ValueError("That photo is too long and narrow to read.")
    try:
        im = ImageOps.exif_transpose(im).convert("RGB")
    except Exception:
        raise ValueError("That photo is damaged and can't be opened.") from None
    im.thumbnail((SIDE, SIDE), Image.LANCZOS)
    out = Image.new("RGB", im.size)
    out.paste(im)
    return out


class Limiter:
    """At most `most` photos a minute per visitor. Addresses are kept in memory for that minute only."""

    def __init__(self, most: int = A_MINUTE, clock: Callable[[], float] = time.monotonic):
        self.most, self.clock, self.seen, self.lock = most, clock, {}, threading.Lock()

    def ok(self, who: str) -> bool:
        with self.lock:
            now = self.clock()
            self.seen = {k: q for k, q in self.seen.items() if q[-1] > now - 60}
            q = self.seen.setdefault(who, deque([now - 61]))
            while q and q[0] <= now - 60:
                q.popleft()
            if len(q) >= self.most:
                return False
            q.append(now)
            return True


def make_app(answer: Callable[[Image.Image], dict], hosts=("127.0.0.1", "localhost")) -> FastAPI:
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    limiter, places, one = Limiter(), threading.BoundedSemaphore(WAITING), threading.Lock()
    from .borders import outlines
    land = outlines()

    @app.middleware("http")
    async def headers(request: Request, call_next):
        r = await call_next(request)
        for k, v in HEADERS.items():
            r.headers[k] = v
        return r

    app.add_middleware(TrustedHostMiddleware, allowed_hosts=list(hosts))

    @app.get("/")
    def page():
        return FileResponse(PAGES / "demo" / "index.html")

    @app.get("/{name}.js")
    def script(name: str):
        files = {"globe": PAGES / "globe.js", "demo": PAGES / "demo" / "demo.js"}
        if name not in files:
            raise HTTPException(404)
        return FileResponse(files[name], media_type="text/javascript")

    @app.get("/land")
    def outline():
        return JSONResponse(land)

    def work(data: bytes) -> dict:
        try:
            photo = read_photo(data)
        except ValueError as e:
            raise HTTPException(422, str(e)) from None
        with one:
            out = answer(photo)
        f = io.BytesIO()
        out["photo"].save(f, "JPEG", quality=85)
        return {**out, "photo": "data:image/jpeg;base64," + base64.b64encode(f.getvalue()).decode()}

    @app.post("/answer")
    async def ask(request: Request):
        # An image type can't be posted from another website without the browser asking us first, and we never agree.
        if not request.headers.get("content-type", "").startswith("image/"):
            raise HTTPException(415, "Please send a photo.")
        if not limiter.ok(request.client.host if request.client else "?"):
            raise HTTPException(429, "That's a lot of photos at once. Please wait a minute.")
        data = bytearray()
        async for part in request.stream():
            data += part
            if len(data) > BYTES:
                raise HTTPException(413, "That photo is over 12 MB.")
        if not places.acquire(blocking=False):
            raise HTTPException(503, "Several photos are in line already. Please try again in a moment.")
        try:
            return JSONResponse(await run_in_threadpool(work, bytes(data)))
        except HTTPException:
            raise
        except Exception as e:  # the kind of error only: its text could hold something about the photo
            print(f"answer failed: {type(e).__name__}", flush=True)
            raise HTTPException(500, "Something went wrong with that photo.") from None
        finally:
            places.release()

    return app

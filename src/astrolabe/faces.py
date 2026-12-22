"""Blur faces before any model sees a photo.

YuNet (OpenCV model zoo, MIT) finds the faces: a 230 KB network that runs on
the CPU, so the same code works on the laptop server. It misses very small
faces, so each photo is also searched at an enlarged size and the two sets of
boxes are both blurred.

A blurred face is first shrunk to a few coloured blocks and then smoothed.
Shrinking throws the detail away, so the blur can't be sharpened back.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
from PIL import Image, ImageDraw

from .pins import MODELS

REPO = "opencv/face_detection_yunet"
FILE = "face_detection_yunet_2023mar.onnx"

MIN_SCORE = 0.6  # lower than YuNet's default 0.9: a needless blur costs less than a missed face
LONG_SIDES = (640, 1600)  # search sizes: big faces are found at the first, small ones at the second
TURN_SCORE = 0.7  # for the photo turned on its side: stricter, as hands and signs start to look like faces
MARGIN = 0.25  # grow each box by this share per side, to cover hair and chin
BLOCKS = 5  # a face keeps this many colour blocks across


@lru_cache(maxsize=1)
def _detector():
    import cv2
    from huggingface_hub import hf_hub_download

    cv2.setNumThreads(1)  # callers run several processes; OpenCV's own threads would fight them
    path = hf_hub_download(REPO, FILE, revision=MODELS[REPO])
    return cv2.FaceDetectorYN.create(path, "", (320, 320), MIN_SCORE, 0.3, 5000)


def _search(rgb: np.ndarray, long_sides: tuple[int, ...]) -> np.ndarray:
    import cv2

    h, w = rgb.shape[:2]
    det, found = _detector(), [np.zeros((0, 5))]
    for side in long_sides:
        s = side / max(h, w)
        nw, nh = max(1, round(w * s)), max(1, round(h * s))
        small = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
        det.setInputSize((nw, nh))
        _, out = det.detect(small[:, :, ::-1].copy())  # YuNet expects BGR
        if out is not None:
            box = out[:, [0, 1, 2, 3, 14]].astype(float)
            box[:, [0, 2]] *= w / nw
            box[:, [1, 3]] *= h / nh
            found.append(box)
    return np.concatenate(found)


def find_faces(im: Image.Image, long_sides: tuple[int, ...] = LONG_SIDES, turned: bool = True) -> np.ndarray:
    """Face boxes in the photo's own pixels: (n, 5) of left, top, width, height, score.

    YuNet misses faces that are lying down or strongly tilted, so with `turned`
    the photo is also searched on its left and right side.
    """
    rgb = np.asarray(im.convert("RGB"))
    h, w = rgb.shape[:2]
    found = [_search(rgb, long_sides)]
    for quarter in (1, 3) if turned else ():
        b = _search(np.ascontiguousarray(np.rot90(rgb, quarter)), long_sides)
        b = b[b[:, 4] >= TURN_SCORE]
        found.append(unturn(b, quarter, w, h))
    return np.concatenate(found)


def unturn(b: np.ndarray, quarter: int, w: int, h: int) -> np.ndarray:
    """Boxes found on np.rot90(photo, quarter), quarter 1 or 3, moved back onto the w x h photo."""
    x, y, bw, bh, s = b.T
    return np.stack([w - y - bh, x, bh, bw, s] if quarter == 1 else [y, h - x - bw, bh, bw, s], axis=1)


def blur_boxes(im: Image.Image, boxes: np.ndarray) -> Image.Image:
    """A copy of the photo with an oval over each box blurred beyond recovery."""
    src = im.convert("RGB")
    out = src.copy()
    for x, y, w, h in np.asarray(boxes, float)[:, :4]:
        left, top = max(0, int(x - MARGIN * w)), max(0, int(y - MARGIN * h))
        right, bottom = min(src.width, int(np.ceil(x + (1 + MARGIN) * w))), min(src.height, int(np.ceil(y + (1 + MARGIN) * h)))
        if right <= left or bottom <= top:
            continue
        size = (right - left, bottom - top)
        # Read from the original, so overlapping boxes don't depend on their order.
        patch = src.crop((left, top, right, bottom)).resize((BLOCKS, BLOCKS), Image.BOX).resize(size, Image.BICUBIC)
        mask = Image.new("L", size, 0)
        ImageDraw.Draw(mask).ellipse((0, 0, size[0] - 1, size[1] - 1), fill=255)
        out.paste(patch, (left, top), mask)
    return out


def blur_faces(im: Image.Image) -> tuple[Image.Image, np.ndarray]:
    """The photo with every detected face blurred, and the boxes that were blurred."""
    boxes = find_faces(im)
    return (blur_boxes(im, boxes) if len(boxes) else im.convert("RGB")), boxes

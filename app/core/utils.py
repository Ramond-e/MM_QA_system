"""Image conversion and storage for pictures attached to a memory."""

import os
import time

import cv2
import numpy as np
from PIL import Image

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))


def to_bgr(pil):
    return cv2.cvtColor(np.array(pil.convert("RGB")), cv2.COLOR_RGB2BGR)


def to_pil(bgr):
    return Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))


def whole_box(bgr):
    height, width = bgr.shape[:2]
    return [0, 0, width, height]


def save_img(pil, folder=None):
    folder = folder or os.path.join(ROOT, "data", "images")
    os.makedirs(folder, exist_ok=True)
    name = f"{time.time_ns()}.png"
    pil.save(os.path.join(folder, name))
    return name

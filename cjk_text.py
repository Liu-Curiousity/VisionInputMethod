from __future__ import annotations

import os
from functools import lru_cache
from typing import Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


def _default_windows_cjk_fonts():
    # Good defaults on most Windows installs.
    win = os.environ.get("WINDIR", r"C:\\Windows")
    fonts_dir = os.path.join(win, "Fonts")
    return [
        os.path.join(fonts_dir, "msyh.ttc"),  # Microsoft YaHei
        os.path.join(fonts_dir, "msyhbd.ttc"),
        os.path.join(fonts_dir, "simhei.ttf"),  # SimHei
        os.path.join(fonts_dir, "simsun.ttc"),  # SimSun
        os.path.join(fonts_dir, "simkai.ttf"),
    ]


def find_cjk_font_path() -> str | None:
    """Find a CJK-capable font file.

    Order:
      1) env CJK_FONT_PATH
      2) common Windows fonts

    Returns None if not found.
    """

    env = os.environ.get("CJK_FONT_PATH")
    if env and os.path.isfile(env):
        return env

    for p in _default_windows_cjk_fonts():
        if os.path.isfile(p):
            return p

    return None


@lru_cache(maxsize=32)
def _load_font(font_path: str, font_size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(font_path, font_size)


def get_text_size(text: str, *, font_size: int = 28, font_path: str | None = None) -> Tuple[int, int]:
    """Measure text size (w, h) in pixels using PIL."""

    font_path = font_path or find_cjk_font_path()
    if not font_path:
        # Fallback size; caller can still draw ASCII with cv2.putText.
        return (len(text) * font_size, font_size)

    font = _load_font(font_path, font_size)
    dummy = Image.new("RGB", (1, 1), (0, 0, 0))
    draw = ImageDraw.Draw(dummy)
    left, top, right, bottom = draw.textbbox((0, 0), text, font=font)
    return int(right - left), int(bottom - top)


def put_text_unicode(
    bgr: np.ndarray,
    text: str,
    org: Tuple[int, int],
    *,
    font_size: int = 28,
    color: Tuple[int, int, int] = (255, 255, 255),
    font_path: str | None = None,
) -> None:
    """Draw unicode text onto an OpenCV BGR image in-place.

    Args:
        bgr: OpenCV image in BGR (uint8).
        text: Unicode string to draw.
        org: (x, y) top-left corner.
        font_size: pixel size.
        color: BGR color.
        font_path: Optional font path. If not set, auto-detect.

    Notes:
        - If no font is found, this function draws nothing (rather than crashing).
        - For best results on Windows, install/use Microsoft YaHei (msyh.ttc).
    """

    if bgr is None or bgr.size == 0 or not text:
        return

    font_path = font_path or find_cjk_font_path()
    if not font_path:
        return

    h, w = bgr.shape[:2]
    x, y = int(org[0]), int(org[1])
    if x >= w or y >= h:
        return

    # Convert to PIL Image (RGB) for drawing
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(rgb)
    draw = ImageDraw.Draw(pil_img)

    font = _load_font(font_path, int(font_size))
    # PIL expects RGB; our input color is BGR.
    draw.text((x, y), text, font=font, fill=(int(color[2]), int(color[1]), int(color[0])))

    # Back to OpenCV BGR
    bgr[:, :] = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)


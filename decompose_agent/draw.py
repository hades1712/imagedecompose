"""Deterministic annotation drawing with PIL (replaces the old image-model
'draw boxes' step). Boxes come from each part's normalized bbox; only the short
P-label is drawn, for minimal occlusion. The legend (id -> name) travels as text.
"""
from __future__ import annotations

import io

from PIL import Image, ImageDraw, ImageFont

from .config import FONT_PATH

_COLORS = [
    "#FF3838", "#36D399", "#3B82F6", "#F59E0B", "#A855F7", "#EC4899",
    "#14B8A6", "#EF4444", "#84CC16", "#06B6D4", "#F97316", "#8B5CF6",
    "#10B981", "#E11D48", "#0EA5E9", "#D946EF",
]


def _font(size: int = 20):
    try:
        return ImageFont.truetype(FONT_PATH, size)
    except Exception:
        return ImageFont.load_default()


def to_png(data: bytes) -> bytes:
    """Normalize any input image to PNG bytes (so all downstream mime = image/png)."""
    im = Image.open(io.BytesIO(data)).convert("RGB")
    out = io.BytesIO()
    im.save(out, format="PNG")
    return out.getvalue()


def draw_annotations(src_png: bytes, parts: list[dict]) -> bytes:
    """Draw each part's boxes + short P-label onto the image; return PNG bytes."""
    im = Image.open(io.BytesIO(src_png)).convert("RGB")
    W, H = im.size
    d = ImageDraw.Draw(im)
    font = _font(20)
    for i, p in enumerate(parts):
        c = _COLORS[i % len(_COLORS)]
        for box in p.get("boxes") or []:
            ymin, xmin, ymax, xmax = box
            x0, y0 = xmin / 1000 * W, ymin / 1000 * H
            x1, y1 = xmax / 1000 * W, ymax / 1000 * H
            d.rectangle([x0, y0, x1, y1], outline=c, width=3)
            tag = p["id"]
            tb = d.textbbox((0, 0), tag, font=font)
            tw, th = tb[2] - tb[0], tb[3] - tb[1]
            d.rectangle([x0 + 1, y0 + 1, x0 + tw + 7, y0 + th + 7], fill=c)
            d.text((x0 + 4, y0 + 2), tag, fill="white", font=font)
    out = io.BytesIO()
    im.save(out, format="PNG")
    return out.getvalue()


def legend_text(parts: list[dict]) -> str:
    """Text legend passed downstream (to the four-view / image model)."""
    lines = [
        f'{p["id"]} = {p["name"]}' + ("（左右对称）" if p.get("symmetric") else "")
        for p in parts
    ]
    return "图中各标签对应的组件:\n" + "\n".join(lines)


def legend_dict(parts: list[dict]) -> dict:
    return {p["id"]: p["name"] for p in parts}


def iou(a: list[int], b: list[int]) -> float:
    """两个 [ymin,xmin,ymax,xmax] 框的交并比 (0~1)。"""
    ay0, ax0, ay1, ax1 = a
    by0, bx0, by1, bx1 = b
    iw = max(0, min(ax1, bx1) - max(ax0, bx0))
    ih = max(0, min(ay1, by1) - max(ay0, by0))
    inter = iw * ih
    if inter == 0:
        return 0.0
    union = (ay1 - ay0) * (ax1 - ax0) + (by1 - by0) * (bx1 - bx0) - inter
    return inter / union if union > 0 else 0.0


# --------------------------------------------------------------------------- #
# Crop — isolate a part from the original at its true proportions
# --------------------------------------------------------------------------- #
def crop_part(src_png: bytes, boxes: list[list[int]], pad: float = 0.04) -> bytes:
    """从原图按 bbox 裁出该组件(带少量留边)。对称件传 boxes,取第一个框(单侧)。
    裁切图保留组件的真实长宽比与内部比例,作为四视图生成的比例锚点。"""
    im = Image.open(io.BytesIO(src_png)).convert("RGB")
    W, H = im.size
    b = boxes[0]
    y0, x0, y1, x1 = b[0] / 1000 * H, b[1] / 1000 * W, b[2] / 1000 * H, b[3] / 1000 * W
    pw, ph = (x1 - x0) * pad, (y1 - y0) * pad
    box = (max(0, x0 - pw), max(0, y0 - ph), min(W, x1 + pw), min(H, y1 + ph))
    out = io.BytesIO()
    im.crop(box).save(out, format="PNG")
    return out.getvalue()

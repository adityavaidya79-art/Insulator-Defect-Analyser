"""Turn the model's class activation map into boxes around the defect (drawn in red) and a heatmap.

The classifier only labels the whole image; the activation map shows which parts of the image drove the
defect score. Boxes are therefore approximate pointers to the defect, not measured outlines.
Pure numpy/PIL (no scipy/OpenCV), so it adds nothing to the hosted app's install or memory.
"""
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont

CAM_THRESH = 0.45      # pixels at >= this fraction of the map's peak form candidate regions
MIN_AREA = 0.004       # ignore regions smaller than this fraction of the image
MAX_BOXES = 3
SECONDARY_PEAK = 0.75  # extra boxes only for regions whose own peak is >= this fraction of the max
LARGE_REGION = 0.10    # a region covering more than this fraction of the image ...
CORE_THRESH = 0.70     # ... is boxed only where the map is >= this fraction of its peak
WORK_SIDE = 256        # regions are found on a copy of the map at most this many pixels on its long side

RED = (230, 0, 0)


def _label(mask):
    """4-connected component labelling of a 2-D bool array."""
    h, w = mask.shape
    m = mask.tolist()
    labels = np.zeros((h, w), np.int32)
    lab = labels.tolist()
    n = 0
    for y0, x0 in zip(*np.nonzero(mask)):
        if lab[y0][x0]:
            continue
        n += 1
        lab[y0][x0] = n
        stack = [(y0, x0)]
        while stack:
            y, x = stack.pop()
            for ny, nx in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
                if 0 <= ny < h and 0 <= nx < w and m[ny][nx] and not lab[ny][nx]:
                    lab[ny][nx] = n
                    stack.append((ny, nx))
    return np.array(lab, np.int32), n


def find_regions(cam, width, height):
    """cam: 2-D tensor (the activation map for the predicted defect class, already ReLU'd).
    Returns up to MAX_BOXES dicts {"box": [x0, y0, x1, y1] in image pixels, "peak", "area_frac"}."""
    s = min(1.0, WORK_SIDE / max(width, height))
    ww, wh = max(1, round(width * s)), max(1, round(height * s))
    m = F.interpolate(cam[None, None].float(), size=(wh, ww), mode="bilinear", align_corners=False)[0, 0].numpy()
    if m.max() <= 0:
        return []
    m = m / m.max()
    labels, n = _label(m >= CAM_THRESH)
    sx, sy = width / ww, height / wh
    regions = []
    for i in range(1, n + 1):
        comp = labels == i
        area = float(comp.mean())
        if area < MIN_AREA:
            continue
        peak = float(m[comp].max())
        if area > LARGE_REGION:  # very broad region: box only its core so the box stays informative
            comp = comp & (m >= CORE_THRESH * peak)
        ys, xs = np.nonzero(comp)
        box = [int(xs.min() * sx), int(ys.min() * sy),
               min(width - 1, int((xs.max() + 1) * sx)), min(height - 1, int((ys.max() + 1) * sy))]
        regions.append({"box": box, "peak": round(peak, 3), "area_frac": round(area, 4)})
    regions.sort(key=lambda r: -r["peak"])
    return [r for j, r in enumerate(regions) if j == 0 or r["peak"] >= SECONDARY_PEAK][:MAX_BOXES]


def _fit(img, max_side):
    img = img.convert("RGB")
    s = min(1.0, max_side / max(img.size))
    if s < 1:
        return img.resize((round(img.width * s), round(img.height * s)), Image.LANCZOS), s
    return img.copy(), s


def _jet(v):
    """Jet colour map (blue -> cyan -> yellow -> red) for an array of values in 0..1, as uint8 RGB."""
    rgb = np.stack([1.5 - np.abs(4 * v - 3), 1.5 - np.abs(4 * v - 2), 1.5 - np.abs(4 * v - 1)], axis=-1)
    return (np.clip(rgb, 0, 1) * 255).astype(np.uint8)


def heatmap_overlay(img, activation_map, max_side=1280, alpha=0.45):
    """Return a copy of img (downscaled to max_side) with the activation map blended on top in jet colours:
    red where the defect score came from, blue where nothing contributed."""
    img, _ = _fit(img, max_side)
    cam = torch.tensor(activation_map, dtype=torch.float32)[None, None]
    cam = F.interpolate(cam, size=(img.height, img.width), mode="bilinear", align_corners=False)[0, 0].numpy()
    cam = np.clip(cam / max(float(cam.max()), 1e-8), 0, 1)
    return Image.blend(img, Image.fromarray(_jet(cam)), alpha)


def _font(size):
    for f in ("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
              "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf"):
        if Path(f).exists():
            return ImageFont.truetype(f, size)
    return ImageFont.load_default(size=size)


def draw_regions(img, regions, label, max_side=1280):
    """Return a copy of img (downscaled to max_side) with a red box and tag "D1: label" per region."""
    img, s = _fit(img, max_side)
    d = ImageDraw.Draw(img)
    W, H = img.size
    lw = max(3, round(max(W, H) / 200))
    fnt = _font(max(14, round(max(W, H) / 32)))
    for k, r in enumerate(regions, 1):
        x0, y0, x1, y1 = (round(v * s) for v in r["box"])
        d.rectangle([x0, y0, x1, y1], outline=RED, width=lw)
        text = f"D{k}: {label}"
        tb = d.textbbox((0, 0), text, font=fnt)
        tw, th = tb[2] - tb[0], tb[3] - tb[1]
        pad = lw
        ty = y0 - th - 2 * pad if y0 - th - 2 * pad >= 0 else min(y1 + pad, H - th - 2 * pad)
        tx = min(max(x0, 0), max(0, W - tw - 2 * pad))
        d.rectangle([tx, ty, tx + tw + 2 * pad, ty + th + 2 * pad], fill=RED)
        d.text((tx + pad, ty + pad - tb[1]), text, fill="white", font=fnt)
    return img

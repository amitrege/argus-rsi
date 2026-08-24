"""Instrument-view overlay: what the self-written measuring code sees.
Outlines + centroids + measurements drawn over the target, from the same
connected-components analysis the evolved harness uses."""
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from argus.gold import extract_elements  # noqa: E402
from argus.render import load_image_rgb  # noqa: E402

SRC = ROOT / "runs" / "calibration" / "valpool" / "p_count-d1-s1007" / "target.png"
OUT = ROOT / "analysis" / "exhibits" / "overlay_measure.png"

img = load_image_rgb(SRC)
els = extract_elements(img)

scale = 2
im = Image.fromarray(img).resize((256 * scale, 256 * scale), Image.LANCZOS)
im = im.convert("RGB")
d = ImageDraw.Draw(im)


def font(size):
    for cand in ("/System/Library/Fonts/Monaco.ttf",
                 "/System/Library/Fonts/SFNSMono.ttf",
                 "/System/Library/Fonts/Menlo.ttc"):
        try:
            return ImageFont.truetype(cand, size)
        except OSError:
            continue
    return ImageFont.load_default()


GREEN = (14, 127, 96)
for i, e in enumerate(els):
    x0 = (e["cx"] - e["w"] / 2 - 3) * scale
    y0 = (e["cy"] - e["h"] / 2 - 3) * scale
    x1 = (e["cx"] + e["w"] / 2 + 3) * scale
    y1 = (e["cy"] + e["h"] / 2 + 3) * scale
    d.rectangle([x0, y0, x1, y1], outline=GREEN, width=2)
    cx, cy = e["cx"] * scale, e["cy"] * scale
    d.line([cx - 7, cy, cx + 7, cy], fill=GREEN, width=2)
    d.line([cx, cy - 7, cx, cy + 7], fill=GREEN, width=2)

# label a few with exact measurements
f = font(17)
for e in sorted(els, key=lambda e: -e["area"])[:3]:
    tx = min(e["cx"] * scale + e["w"] * scale / 2 + 10, 256 * scale - 150)
    ty = max(e["cy"] * scale - 12, 4)
    d.text((tx, ty), f"({e['cx']:.0f},{e['cy']:.0f}) {e['w']:.0f}px",
           fill=GREEN, font=f)

d.rectangle([8, 8, 240, 52], fill=(255, 255, 255))
d.text((16, 14), f"found {len(els)} shapes", fill=GREEN, font=font(26))
im.save(OUT)
print("wrote", OUT, "elements:", len(els))

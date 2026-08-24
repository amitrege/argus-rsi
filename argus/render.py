"""SVG rendering and image loading. Rendering is 'physics' — available to every
arm, every baseline, every verifier. White background enforced everywhere for
comparability."""
from __future__ import annotations

import io
import re
from pathlib import Path

import cairosvg
import numpy as np
from PIL import Image

CANVAS = 256


class RenderError(Exception):
    pass


def extract_svg(text: str) -> str:
    """Pull the LAST <svg>...</svg> block out of a model reply."""
    matches = re.findall(r"<svg[\s\S]*?</svg>", text)
    if not matches:
        raise RenderError("no <svg> block found in reply")
    return matches[-1]


def render_svg(svg: str, size: int = CANVAS) -> np.ndarray:
    """Render SVG to an RGB array on white. Raises RenderError on bad SVG."""
    if "<svg" not in svg:
        raise RenderError("not an svg")
    if re.search(r"<(script|image|foreignObject|use)\b", svg, re.I):
        raise RenderError("disallowed element (script/image/foreignObject/use)")
    if re.search(r"href\s*=", svg, re.I):
        raise RenderError("external references not allowed")
    try:
        png = cairosvg.svg2png(bytestring=svg.encode(), output_width=size,
                               output_height=size, background_color="white")
    except Exception as e:  # cairosvg raises many types
        raise RenderError(f"render failed: {e}") from e
    return np.array(Image.open(io.BytesIO(png)).convert("RGB"))


def save_png(img: np.ndarray, path: str | Path) -> str:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(img).save(p)
    return str(p)


def load_image_rgb(path: str | Path, size: int = CANVAS) -> np.ndarray:
    """Load any raster image, composite onto white, resize to canvas."""
    img = Image.open(path).convert("RGBA")
    if img.size != (size, size):
        img = img.resize((size, size), Image.LANCZOS)
    bg = Image.new("RGBA", (size, size), "white")
    return np.array(Image.alpha_composite(bg, img).convert("RGB"))

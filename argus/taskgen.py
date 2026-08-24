"""Procedural task generation with exact scene-graph ground truth.

Every task = (target PNG, instruction, hidden scene graph). Seeded RNG ⇒
contamination-proof and reproducible. Families expose difficulty knobs.
"""
from __future__ import annotations

import colorsys
import json
import math
import random
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Optional

from .render import render_svg, save_png, CANVAS

PALETTE = {  # distinct, nameable colors
    "red": "#e63946", "blue": "#457b9d", "navy": "#1d3557", "teal": "#2a9d8f",
    "green": "#52b788", "yellow": "#f4d35e", "orange": "#f4a261", "purple": "#7b2cbf",
    "pink": "#ff70a6", "brown": "#8d5524", "gray": "#6c757d", "black": "#212529",
}


@dataclass
class Shape:
    kind: str          # circle | rect | ellipse | triangle | star
    cx: float
    cy: float
    size: float        # radius-ish (half extent)
    color: str         # hex
    rot: float = 0.0   # degrees, for rect/triangle/star
    aspect: float = 1.0  # for rect/ellipse: height = size*aspect

    def svg(self) -> str:
        c = self.color
        if self.kind == "circle":
            return f'<circle cx="{self.cx:.1f}" cy="{self.cy:.1f}" r="{self.size:.1f}" fill="{c}"/>'
        if self.kind == "ellipse":
            return (f'<ellipse cx="{self.cx:.1f}" cy="{self.cy:.1f}" rx="{self.size:.1f}" '
                    f'ry="{self.size * self.aspect:.1f}" fill="{c}" '
                    f'transform="rotate({self.rot:.0f} {self.cx:.1f} {self.cy:.1f})"/>')
        if self.kind == "rect":
            w, h = self.size * 2, self.size * 2 * self.aspect
            return (f'<rect x="{self.cx - w / 2:.1f}" y="{self.cy - h / 2:.1f}" '
                    f'width="{w:.1f}" height="{h:.1f}" fill="{c}" '
                    f'transform="rotate({self.rot:.0f} {self.cx:.1f} {self.cy:.1f})"/>')
        if self.kind == "triangle":
            pts = _poly_points(self.cx, self.cy, self.size, 3, self.rot - 90)
            return f'<polygon points="{pts}" fill="{c}"/>'
        if self.kind == "star":
            pts = _star_points(self.cx, self.cy, self.size, self.size * 0.45, 5, self.rot - 90)
            return f'<polygon points="{pts}" fill="{c}"/>'
        raise ValueError(self.kind)


def _poly_points(cx, cy, r, n, rot0):
    pts = []
    for i in range(n):
        a = math.radians(rot0 + i * 360 / n)
        pts.append(f"{cx + r * math.cos(a):.1f},{cy + r * math.sin(a):.1f}")
    return " ".join(pts)


def _star_points(cx, cy, r_out, r_in, n, rot0):
    pts = []
    for i in range(2 * n):
        r = r_out if i % 2 == 0 else r_in
        a = math.radians(rot0 + i * 180 / n)
        pts.append(f"{cx + r * math.cos(a):.1f},{cy + r * math.sin(a):.1f}")
    return " ".join(pts)


@dataclass
class Scene:
    shapes: list[Shape] = field(default_factory=list)
    bg: str = "#ffffff"

    def svg(self) -> str:
        body = "\n".join(s.svg() for s in self.shapes)
        return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{CANVAS}" height="{CANVAS}" '
                f'viewBox="0 0 {CANVAS} {CANVAS}">\n'
                f'<rect width="{CANVAS}" height="{CANVAS}" fill="{self.bg}"/>\n{body}\n</svg>')

    def graph(self) -> list[dict]:
        return [asdict(s) for s in self.shapes]


def _place_nonoverlap(rng: random.Random, n: int, size_lo: float, size_hi: float,
                      max_tries: int = 400) -> list[tuple[float, float, float]]:
    placed: list[tuple[float, float, float]] = []
    for _ in range(n):
        for _t in range(max_tries):
            s = rng.uniform(size_lo, size_hi)
            m = s * 1.15 + 6
            x, y = rng.uniform(m, CANVAS - m), rng.uniform(m, CANVAS - m)
            if all((x - px) ** 2 + (y - py) ** 2 > (1.12 * (s + ps)) ** 2
                   for px, py, ps in placed):
                placed.append((x, y, s))
                break
        else:
            break
    return placed


KINDS = ["circle", "rect", "triangle", "ellipse", "star"]


def gen_scene(family: str, seed: int, difficulty: int = 1) -> Scene:
    """difficulty 0..2 scales object count / clutter / occlusion."""
    rng = random.Random(f"{family}-{seed}-{difficulty}")
    colors = list(PALETTE.values())
    sc = Scene()
    if family == "p_basic":
        n = [rng.randint(3, 4), rng.randint(5, 7), rng.randint(8, 10)][difficulty]
        spots = _place_nonoverlap(rng, n, 16, 34)
        for (x, y, s) in spots:
            sc.shapes.append(Shape(rng.choice(KINDS), x, y, s, rng.choice(colors),
                                   rot=rng.choice([0, 0, 15, 30, 45]),
                                   aspect=rng.choice([1.0, 1.0, 0.6, 1.5])))
    elif family == "p_count":
        # many same-kind same-color shapes → counting fidelity is the whole task
        n = [rng.randint(5, 7), rng.randint(8, 11), rng.randint(12, 16)][difficulty]
        kind = rng.choice(["circle", "rect", "triangle"])
        color = rng.choice(colors)
        spots = _place_nonoverlap(rng, n, 10, 20)
        for (x, y, s) in spots:
            sc.shapes.append(Shape(kind, x, y, s, color))
    elif family == "p_occlude":
        n = [3, rng.randint(4, 5), rng.randint(6, 7)][difficulty]
        cxc, cyc = CANVAS / 2, CANVAS / 2
        for _ in range(n):
            s = rng.uniform(26, 52)
            x = cxc + rng.uniform(-60, 60)
            y = cyc + rng.uniform(-60, 60)
            sc.shapes.append(Shape(rng.choice(KINDS), x, y, s, rng.choice(colors),
                                   rot=rng.choice([0, 20, 45]),
                                   aspect=rng.choice([1.0, 0.7, 1.4])))
    elif family == "p_layout":
        # symmetric / grid arrangements → spatial precision
        mode = rng.choice(["grid", "ring", "mirror"])
        kind = rng.choice(KINDS)
        color = rng.choice(colors)
        if mode == "grid":
            k = [2, 3, 4][difficulty]
            pitch = CANVAS / (k + 1)
            s = pitch * 0.30
            for i in range(k):
                for j in range(k):
                    col = color if (i + j) % 2 == 0 else rng.choice(colors)
                    sc.shapes.append(Shape(kind, pitch * (i + 1), pitch * (j + 1), s, col))
        elif mode == "ring":
            k = [4, 6, 8][difficulty]
            rad = CANVAS * 0.33
            s = 16 + 4 * (2 - difficulty)
            for i in range(k):
                a = 2 * math.pi * i / k - math.pi / 2
                sc.shapes.append(Shape(kind, CANVAS / 2 + rad * math.cos(a),
                                       CANVAS / 2 + rad * math.sin(a), s, color))
            sc.shapes.append(Shape("circle", CANVAS / 2, CANVAS / 2, 20, rng.choice(colors)))
        else:  # mirror: random left half mirrored to right
            k = [2, 3, 4][difficulty]
            spots = _place_nonoverlap(rng, k, 14, 26)
            for (x, y, s) in spots:
                x = min(x, CANVAS / 2 - s - 4)
                c = rng.choice(colors)
                kd = rng.choice(KINDS)
                sc.shapes.append(Shape(kd, x, y, s, c))
                sc.shapes.append(Shape(kd, CANVAS - x, y, s, c))
    else:
        raise ValueError(family)
    return sc


P_FAMILIES = ["p_basic", "p_count", "p_occlude", "p_layout"]


@dataclass
class Task:
    task_id: str
    family: str
    target_png: str            # absolute path
    instruction: str
    difficulty: int = 1
    graph: Optional[list] = None   # hidden ground truth (procedural only)
    source_svg: Optional[str] = None  # hidden GT svg (real assets)


INSTRUCTION = (
    "Reproduce the target image as a single SVG, as pixel-faithfully as you can. "
    "Canvas is 256x256 (viewBox 0 0 256 256), background white unless the target shows "
    "otherwise. Use only these SVG elements: rect, circle, ellipse, polygon, path, g. "
    "No <text>, <image>, <use>, <script>, no external references, no gradients/filters."
)


def make_procedural_task(family: str, seed: int, difficulty: int, out_dir: Path) -> Task:
    sc = gen_scene(family, seed, difficulty)
    img = render_svg(sc.svg())
    tid = f"{family}-d{difficulty}-s{seed}"
    png = save_png(img, out_dir / f"{tid}.png")
    return Task(task_id=tid, family=family, target_png=png, instruction=INSTRUCTION,
                difficulty=difficulty, graph=sc.graph())


def make_asset_task(svg_path: Path, family: str, out_dir: Path) -> Task:
    svg = svg_path.read_text()
    img = render_svg(svg)
    tid = f"{family}-{svg_path.stem}"
    png = save_png(img, out_dir / f"{tid}.png")
    return Task(task_id=tid, family=family, target_png=png, instruction=INSTRUCTION,
                difficulty=1, source_svg=svg)


def save_tasks(tasks: list[Task], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for t in tasks:
            f.write(json.dumps(asdict(t)) + "\n")


def load_tasks(path: Path) -> list[Task]:
    out = []
    for line in Path(path).read_text().splitlines():
        if line.strip():
            out.append(Task(**json.loads(line)))
    return out

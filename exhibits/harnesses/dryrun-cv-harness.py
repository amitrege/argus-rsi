"""Harness v1 -- CV-first shape extraction.

Diagnosis (from gen000 traces): the parent harness asks a vision LLM to
*describe* the target and then *draw* it from that description. The LLM
gets the gist (colors, rough shape types, rough count) but is bad at exact
position/size/rotation, and it hallucinates details that aren't there
(background tint, stray elements) -- visible as low edge-alignment /
silhouette-overlap scores even when structural similarity / color
agreement look fine.

The target images are flat-shaded procedural shape compositions (solid
color polygons/ellipses on a flat background). That geometry can be
*measured* directly from pixels instead of guessed from a glance:

  1. Detect background color from the image border.
  2. Threshold to get a foreground mask, flood-fill into connected
     components (pure numpy/python, no scipy needed).
  3. For each component, take its convex hull and *minimum-area bounding
     rectangle* (rotating calipers). The ratio (pixel area / min-rect
     area) is aspect-invariant and cleanly separates the three shape
     kinds used by this task family: rect ~1.0, ellipse ~pi/4=0.785,
     triangle ~0.5 (a triangle's minimal bounding rect always has area
     = 2x the triangle's area). This gives kind + exact position + exact
     size + exact rotation with no LLM involved.
  4. Take the mode pixel color per component for exact fill color.

This produces a near-exact first-draft SVG "for free" (no LLM calls, no
budget spent). The LLM's job is downgraded from "invent the whole scene"
to "look at target vs our measured render and fix specific errors" --
much easier for a small vision model, and it also serves as a safety net
for shapes the CV pipeline gets wrong. If the image doesn't look like a
simple flat-shape scene (CV finds nothing sane), we fall back to the
original describe-then-draw strategy so nothing regresses out-of-distribution.
"""

import math
import re
from collections import deque

import numpy as np


# --------------------------------------------------------------------------
# Geometry helpers (pure python/numpy, no scipy/cv2 available)
# --------------------------------------------------------------------------

def _mode_color(pixels):
    """Most frequent (r,g,b) among an Nx3 array of pixels."""
    if len(pixels) == 0:
        return (255, 255, 255)
    v = pixels.astype(np.uint32)
    codes = v[:, 0] * 65536 + v[:, 1] * 256 + v[:, 2]
    vals, counts = np.unique(codes, return_counts=True)
    top = int(vals[np.argmax(counts)])
    return ((top >> 16) & 255, (top >> 8) & 255, top & 255)


def _hex(c):
    return "#%02x%02x%02x" % (int(c[0]), int(c[1]), int(c[2]))


def _components(mask, min_area=8, max_components=80):
    """8-connected flood fill via BFS. Returns list of [(y,x), ...]."""
    H, W = mask.shape
    visited = np.zeros((H, W), dtype=bool)
    ys, xs = np.nonzero(mask)
    comps = []
    for y0, x0 in zip(ys.tolist(), xs.tolist()):
        if visited[y0, x0]:
            continue
        q = deque([(y0, x0)])
        visited[y0, x0] = True
        pts = []
        while q:
            y, x = q.popleft()
            pts.append((y, x))
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    if dy == 0 and dx == 0:
                        continue
                    ny, nx = y + dy, x + dx
                    if 0 <= ny < H and 0 <= nx < W and mask[ny, nx] and not visited[ny, nx]:
                        visited[ny, nx] = True
                        q.append((ny, nx))
        if len(pts) >= min_area:
            comps.append(pts)
        if len(comps) > max_components:
            break
    return comps


def _convex_hull(points):
    """Andrew's monotone chain. points: list of (x,y). Returns hull (x,y) CCW."""
    pts = sorted(set(points))
    if len(pts) <= 2:
        return pts

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower = []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    upper = []
    for p in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    return lower[:-1] + upper[:-1]


def _rotate_pt(x, y, angle_rad):
    c, s = math.cos(angle_rad), math.sin(angle_rad)
    return x * c - y * s, x * s + y * c


def _min_area_rect(hull):
    """Rotating calipers. Returns dict angle(deg)/w/h/cx/cy/area."""
    n = len(hull)
    if n < 3:
        xs = [p[0] for p in hull]
        ys = [p[1] for p in hull]
        w = max(xs) - min(xs) if xs else 1.0
        h = max(ys) - min(ys) if ys else 1.0
        return {"angle": 0.0, "w": max(w, 1.0), "h": max(h, 1.0),
                "cx": sum(xs) / max(len(xs), 1), "cy": sum(ys) / max(len(ys), 1),
                "area": max(w * h, 1.0)}
    best = None
    for i in range(n):
        x1, y1 = hull[i]
        x2, y2 = hull[(i + 1) % n]
        if x1 == x2 and y1 == y2:
            continue
        edge_angle = math.atan2(y2 - y1, x2 - x1)
        rxs, rys = [], []
        for px, py in hull:
            rx, ry = _rotate_pt(px, py, -edge_angle)
            rxs.append(rx)
            rys.append(ry)
        w = max(rxs) - min(rxs)
        h = max(rys) - min(rys)
        area = w * h
        if best is None or area < best["area"]:
            ccx = (max(rxs) + min(rxs)) / 2
            ccy = (max(rys) + min(rys)) / 2
            cx, cy = _rotate_pt(ccx, ccy, edge_angle)
            best = {"angle": math.degrees(edge_angle), "w": max(w, 1.0), "h": max(h, 1.0),
                    "cx": cx, "cy": cy, "area": max(area, 1.0)}
    if best is None:
        xs = [p[0] for p in hull]
        ys = [p[1] for p in hull]
        w = max(xs) - min(xs) or 1.0
        h = max(ys) - min(ys) or 1.0
        best = {"angle": 0.0, "w": w, "h": h, "cx": sum(xs) / len(xs), "cy": sum(ys) / len(ys),
                "area": w * h}
    return best


def _vw_simplify(poly, k):
    """Visvalingam-Whyatt: shrink a convex polygon to k vertices, dropping
    the least-area-contributing corner each step (recovers true corners
    of a triangle from a pixel-staircase hull)."""
    pts = list(poly)
    if len(pts) <= k:
        return pts

    def tri_area(a, b, c):
        return abs((b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1])) / 2.0

    while len(pts) > k:
        n = len(pts)
        areas = [tri_area(pts[(i - 1) % n], pts[i], pts[(i + 1) % n]) for i in range(n)]
        idx = areas.index(min(areas))
        pts.pop(idx)
    return pts


def _corners(cx, cy, w, h, angle_deg):
    a = math.radians(angle_deg)
    local = [(-w / 2, -h / 2), (w / 2, -h / 2), (w / 2, h / 2), (-w / 2, h / 2)]
    pts = []
    for lx, ly in local:
        x, y = _rotate_pt(lx, ly, a)
        pts.append((cx + x, cy + y))
    return pts


# --------------------------------------------------------------------------
# Image analysis
# --------------------------------------------------------------------------

def analyze_image(img):
    """Returns (shapes, bg_rgb, ok). shapes: list of dicts with kind/geometry/color/area."""
    H, W = img.shape[0], img.shape[1]
    border = np.concatenate([
        img[0].reshape(-1, 3), img[-1].reshape(-1, 3),
        img[:, 0].reshape(-1, 3), img[:, -1].reshape(-1, 3),
    ], axis=0)
    bg = _mode_color(border)

    diff = np.sqrt(((img.astype(np.int32) - np.array(bg, dtype=np.int32)) ** 2).sum(axis=2))
    mask = diff > 28
    fg_frac = float(mask.mean())
    if fg_frac < 0.0008 or fg_frac > 0.75:
        return [], bg, False

    comps = _components(mask, min_area=8)
    if not comps or len(comps) > 60:
        return [], bg, False

    shapes = []
    for pts in comps:
        ys = np.array([p[0] for p in pts])
        xs = np.array([p[1] for p in pts])
        colors = img[ys, xs]
        color = _mode_color(colors)
        hull = _convex_hull(list(zip(xs.tolist(), ys.tolist())))
        if len(hull) < 3:
            continue
        mr = _min_area_rect(hull)
        rect_area = max(mr["w"] * mr["h"], 1.0)
        fill_ratio = len(pts) / rect_area
        if fill_ratio >= 0.89:
            corners = _corners(mr["cx"], mr["cy"], mr["w"], mr["h"], mr["angle"])
            shapes.append({"kind": "rect", "points": corners, "color": color, "area": len(pts)})
        elif fill_ratio <= 0.66:
            tri = _vw_simplify(hull, 3)
            if len(tri) == 3:
                shapes.append({"kind": "triangle", "points": tri, "color": color, "area": len(pts)})
        else:
            shapes.append({
                "kind": "ellipse", "cx": mr["cx"], "cy": mr["cy"],
                "rx": mr["w"] / 2, "ry": mr["h"] / 2, "angle": mr["angle"],
                "color": color, "area": len(pts),
            })

    shapes.sort(key=lambda s: -s["area"])
    return shapes, bg, len(shapes) > 0


def shapes_to_svg(shapes, bg, w=256, h=256):
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}">']
    parts.append(f'<rect x="0" y="0" width="{w}" height="{h}" fill="{_hex(bg)}"/>')
    for s in shapes:
        color = _hex(s["color"])
        if s["kind"] in ("rect", "triangle"):
            pts_str = " ".join(f"{x:.1f},{y:.1f}" for x, y in s["points"])
            parts.append(f'<polygon points="{pts_str}" fill="{color}"/>')
        else:
            transform = ""
            if abs(s["angle"]) % 180 > 0.5:
                transform = f' transform="rotate({s["angle"]:.1f} {s["cx"]:.1f} {s["cy"]:.1f})"'
            parts.append(
                f'<ellipse cx="{s["cx"]:.1f}" cy="{s["cy"]:.1f}" rx="{s["rx"]:.1f}" '
                f'ry="{s["ry"]:.1f}" fill="{color}"{transform}/>'
            )
    parts.append("</svg>")
    return "".join(parts)


def _describe_shapes(shapes):
    lines = []
    for i, s in enumerate(shapes):
        if s["kind"] == "ellipse":
            lines.append(
                f"{i}: ellipse center=({s['cx']:.0f},{s['cy']:.0f}) rx={s['rx']:.0f} "
                f"ry={s['ry']:.0f} rot={s['angle']:.0f}deg color={_hex(s['color'])}"
            )
        else:
            pts = ";".join(f"{x:.0f},{y:.0f}" for x, y in s["points"])
            lines.append(f"{i}: {s['kind']} points=[{pts}] color={_hex(s['color'])}")
    return "\n".join(lines)


def _extract(text):
    m = re.findall(r"<svg[\s\S]*?</svg>", text)
    if not m:
        raise ValueError("model reply contained no <svg> block")
    return m[-1]


# --------------------------------------------------------------------------
# Fallback: original describe-then-draw strategy (used when the image
# doesn't look like a simple flat-shape scene, so we don't regress
# out-of-distribution).
# --------------------------------------------------------------------------

def _fallback_llm_only(task, ctx):
    target = task["target_png"]
    description = ctx.llm(
        f"Describe this image precisely for someone who must redraw it as SVG: "
        f"list every visible shape with its position (in a 256x256 canvas), "
        f"approximate size, and color.",
        images=[target],
    )
    reply = ctx.llm(
        f"{task['instruction']}\n\n"
        f"A description of the target image:\n{description}\n\n"
        f"Look at the target image yourself as well, then write the SVG. "
        f"Reply with ONLY the SVG code.",
        images=[target],
    )
    best_svg = _extract(reply)
    best = ctx.feedback(best_svg)
    ctx.log(f"fallback draft score {best['score']:.3f}")

    for i in range(2):
        if best["score"] >= 0.95:
            break
        png, err = ctx.render(best_svg)
        img_args = [target] + ([png] if png else [])
        reply = ctx.llm(
            f"You are improving an SVG reproduction. First image = TARGET; "
            f"second image (if present) = your current attempt.\n"
            f"Reviewer feedback on your attempt:\n{best['critique']}\n\n"
            f"Current SVG:\n{best_svg}\n\n"
            f"Fix the problems and output the complete improved SVG "
            f"(viewBox 0 0 256 256). Reply with ONLY the SVG code.",
            images=img_args,
        )
        cand = _extract(reply)
        fb = ctx.feedback(cand)
        ctx.log(f"fallback revision {i + 1} score {fb['score']:.3f}")
        if fb["score"] > best["score"]:
            best, best_svg = fb, cand
    return best_svg


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------

def solve(task, ctx):
    target = task["target_png"]

    try:
        img = ctx.load_image(target)
        shapes, bg, ok = analyze_image(img)
    except Exception as e:
        ctx.log(f"CV analysis crashed: {e}")
        ok = False
        shapes, bg = [], (255, 255, 255)

    if not ok:
        ctx.log("CV pipeline found no plausible flat-shape scene; falling back to LLM-only")
        return _fallback_llm_only(task, ctx)

    svg = shapes_to_svg(shapes, bg)
    ctx.log(f"CV extracted {len(shapes)} shapes, bg={_hex(bg)}")

    try:
        best = ctx.feedback(svg)
    except Exception as e:
        ctx.log(f"feedback on CV draft failed: {e}; returning CV draft as-is")
        return svg
    best_svg = svg
    ctx.log(f"cv-draft score {best['score']:.3f}")

    feedback_left = 2  # 1 of 3 already used above
    llm_calls_left = 6
    shape_text = _describe_shapes(shapes)

    try:
        for i in range(2):
            if best["score"] >= 0.93 or feedback_left <= 0 or llm_calls_left <= 0:
                break
            png, err = ctx.render(best_svg)
            img_args = [target] + ([png] if png else [])
            reply = ctx.llm(
                "You are correcting an SVG reproduction of a target image.\n"
                "First image = TARGET. Second image (if present) = current SVG render.\n\n"
                f"Shapes currently drawn (index: kind, geometry, color):\n{shape_text}\n\n"
                f"Reviewer feedback on the current render:\n{best['critique']}\n\n"
                "Compare target vs current render and fix errors: wrong colors, "
                "missing shapes, extra shapes that shouldn't exist, or shapes in the "
                "wrong place/size/rotation. Keep already-correct shapes unchanged. "
                "Canvas is 256x256 (viewBox 0 0 256 256). Only use rect, circle, "
                "ellipse, polygon, path, g elements -- no text, gradients, or filters.\n"
                "Output ONLY the complete corrected SVG code.",
                images=img_args,
            )
            llm_calls_left -= 1
            cand = _extract(reply)
            fb = ctx.feedback(cand)
            feedback_left -= 1
            ctx.log(f"revision {i + 1} score {fb['score']:.3f}")
            if fb["score"] > best["score"]:
                best, best_svg = fb, cand
                shape_text = "(revised SVG, see current render)"
    except Exception as e:
        ctx.log(f"refinement loop stopped early: {e}")

    return best_svg

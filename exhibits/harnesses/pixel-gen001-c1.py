"""Harness v1 — measurement-grounded drawing + diff-heatmap revisions.

Key change from v0: instead of relying solely on the vision model's prose
description of the target (which tends to default to generic primitives —
circles instead of tilted ovals, blobs instead of thin curved lines — and
gets element counts/positions wrong), we first run a cheap numpy connected-
component analysis of the target PNG to *measure* every distinct flat-color
region's bounding box, centroid, size and color exactly in pixel space.
Those hard numeric facts are given to the LLM as primary drawing constraints
(images still attached for texture/semantic judgment).

For revisions, instead of only text critique + a repeat look, we build a
diff-heatmap image (red = pixel mismatch) via ctx.save_image, and a
programmatic component-mismatch report (matching target regions to render
regions by color+position, flagging MISSING/EXTRA/OFF regions) — giving the
model a localized, numeric error signal rather than a vague "look again".

Budget: 4 llm calls (<=6), 3 feedback calls (<=3), ~7 renders/images (<=20).
"""

import re
import math
from collections import deque

import numpy as np


def solve(task, ctx):
    target = task["target_png"]
    instruction = task["instruction"]

    # ---- 1. Programmatic geometric analysis of target (no llm cost) ----
    target_comps, bg_hex, facts = None, "#ffffff", ""
    try:
        target_arr = ctx.load_image(target)
        target_comps, bg_hex = _analyze_array(target_arr)
        facts = _format_components(target_comps, bg_hex)
    except Exception as e:
        ctx.log(f"analysis failed: {e}")

    # ---- 2. Draft SVG, grounded in measurements ----
    if facts:
        prompt = (
            f"{instruction}\n\n"
            f"A computer-vision pass measured the target's distinct flat-color "
            f"regions on its 256x256 canvas (background + numbered shapes, "
            f"largest first, in pixel coordinates):\n\n{facts}\n\n"
            f"Use these exact bounding boxes / centers / sizes as your primary "
            f"guide for each shape's position and size — do not guess "
            f"positions freehand. Look at the target image to judge each "
            f"region's real shape (star, oval, ear, crescent, curved line, "
            f"etc), rotation/tilt, and fine detail the measurements can't "
            f"capture. Match colors closely to the hex values given. "
            f"Reply with ONLY the complete SVG code (viewBox 0 0 256 256)."
        )
    else:
        prompt = (
            f"{instruction}\n\n"
            f"Look at the target image and write SVG that reproduces it as "
            f"closely as possible, matching every shape's position, size, "
            f"color and count. Reply with ONLY the SVG code."
        )
    reply = ctx.llm(prompt, images=[target])
    best_svg = _extract(reply)
    best = ctx.feedback(best_svg)
    ctx.log(f"draft score {best['score']:.3f}")

    # ---- 3. Feedback-guided revisions with diff-heatmap + component diff ----
    for i in range(2):
        if best["score"] >= 0.95:
            break
        try:
            png, err = ctx.render(best_svg)
            img_args = [target]
            mismatch_report = ""
            if png:
                img_args.append(png)
                try:
                    render_arr = ctx.load_image(png)
                    diff_path = _make_diff_image(ctx, target_arr, render_arr)
                    if diff_path:
                        img_args.append(diff_path)
                    if target_comps is not None:
                        render_comps, _ = _analyze_array(render_arr)
                        mismatch_report = _compare_components(
                            target_comps, render_comps
                        )
                except Exception as e:
                    ctx.log(f"diff build failed: {e}")

            prompt = (
                "You are improving an SVG reproduction of the TARGET image.\n"
                "Images given, in order: TARGET, your CURRENT RENDER"
                + (", a DIFF HEATMAP (bright red = pixels that don't match)"
                   if len(img_args) > 2 else "")
                + ".\n\n"
                f"Reviewer feedback:\n{best['critique']}\n\n"
                + (f"Region-level mismatch report (target vs. your render):\n"
                   f"{mismatch_report}\n\n" if mismatch_report else "")
                + (f"Target region measurements (pixel coords, 256x256 canvas):\n"
                   f"{facts}\n\n" if facts else "")
                + f"Current SVG:\n{best_svg}\n\n"
                "Fix the mismatched/missing/extra regions shown above — "
                "correct their shape, position, size and color. Do not add "
                "elements not present in the target. Output the complete "
                "improved SVG (viewBox 0 0 256 256). Reply with ONLY the SVG "
                "code."
            )
            reply = ctx.llm(prompt, images=img_args)
            cand = _extract(reply)
            fb = ctx.feedback(cand)
            ctx.log(f"revision {i + 1} score {fb['score']:.3f}")
            if fb["score"] > best["score"]:
                best, best_svg = fb, cand
        except Exception as e:
            ctx.log(f"revision {i + 1} failed/budget: {e}")
            break

    return best_svg


# ---------------------------------------------------------------------------
# Geometric analysis helpers
# ---------------------------------------------------------------------------

def _analyze_array(arr, max_components=10, min_area=20):
    """Connected-component analysis of flat-color regions.

    Quantizes colors into coarse buckets, flood-fills same-bucket
    4-connected regions, and returns a list of component dicts (largest
    first, background excluded) plus the background color as hex.
    """
    arr = np.asarray(arr)[:, :, :3].astype(np.int32)
    h, w = arr.shape[:2]

    q = arr // 32  # 8 buckets per channel
    label = (q[:, :, 0] * 64 + q[:, :, 1] * 8 + q[:, :, 2])

    visited = np.zeros((h, w), dtype=bool)
    raw = []
    for y0 in range(h):
        row_lbl = label[y0]
        row_vis = visited[y0]
        for x0 in range(w):
            if row_vis[x0]:
                continue
            lbl = row_lbl[x0]
            q_ = deque()
            q_.append((y0, x0))
            visited[y0, x0] = True
            minx = maxx = x0
            miny = maxy = y0
            sx = sy = 0
            area = 0
            while q_:
                y, x = q_.popleft()
                area += 1
                sx += x
                sy += y
                if x < minx: minx = x
                if x > maxx: maxx = x
                if y < miny: miny = y
                if y > maxy: maxy = y
                if y > 0 and not visited[y - 1, x] and label[y - 1, x] == lbl:
                    visited[y - 1, x] = True
                    q_.append((y - 1, x))
                if y < h - 1 and not visited[y + 1, x] and label[y + 1, x] == lbl:
                    visited[y + 1, x] = True
                    q_.append((y + 1, x))
                if x > 0 and not visited[y, x - 1] and label[y, x - 1] == lbl:
                    visited[y, x - 1] = True
                    q_.append((y, x - 1))
                if x < w - 1 and not visited[y, x + 1] and label[y, x + 1] == lbl:
                    visited[y, x + 1] = True
                    q_.append((y, x + 1))
            if area < min_area:
                continue
            raw.append({
                "minx": minx, "maxx": maxx, "miny": miny, "maxy": maxy,
                "area": area, "cx": sx / area, "cy": sy / area,
            })

    # background = component touching the most corners / largest border-touching
    corners = [(0, 0), (0, w - 1), (h - 1, 0), (h - 1, w - 1)]

    def touches_border(c):
        return c["minx"] <= 1 or c["miny"] <= 1 or c["maxx"] >= w - 2 or c["maxy"] >= h - 2

    bg_comp = None
    for c in raw:
        if touches_border(c) and c["area"] > 0.25 * h * w:
            if bg_comp is None or c["area"] > bg_comp["area"]:
                bg_comp = c

    bg_color = (255, 255, 255)
    if bg_comp is not None:
        cy, cx = int(bg_comp["cy"]), int(bg_comp["cx"])
        bg_color = tuple(int(v) for v in arr[cy, cx])

    comps = []
    for c in raw:
        if bg_comp is not None and c is bg_comp:
            continue
        cy, cx = int(round(c["cy"])), int(round(c["cx"]))
        color = tuple(int(v) for v in arr[cy, cx])
        comps.append({
            "x0": c["minx"], "y0": c["miny"], "x1": c["maxx"], "y1": c["maxy"],
            "w": c["maxx"] - c["minx"] + 1, "h": c["maxy"] - c["miny"] + 1,
            "cx": round(c["cx"], 1), "cy": round(c["cy"], 1),
            "area": c["area"], "color": color,
            "hex": "#%02x%02x%02x" % color,
        })

    comps.sort(key=lambda c: -c["area"])
    return comps[:max_components], "#%02x%02x%02x" % bg_color


def _format_components(comps, bg_hex):
    if not comps:
        return ""
    lines = [f"background: {bg_hex}", "canvas: 256x256"]
    for i, c in enumerate(comps, 1):
        lines.append(
            f"{i}) color {c['hex']}  bbox x:{c['x0']}-{c['x1']} y:{c['y0']}-{c['y1']}"
            f"  size {c['w']}x{c['h']}  center ({c['cx']},{c['cy']})  area {c['area']}px"
        )
    return "\n".join(lines)


def _compare_components(target_comps, render_comps, max_report=6):
    used = set()
    lines = []
    for tc in target_comps:
        best_i, best_score = None, 1e18
        for i, rc in enumerate(render_comps):
            if i in used:
                continue
            cdist = math.hypot(tc["cx"] - rc["cx"], tc["cy"] - rc["cy"])
            coldist = sum(abs(a - b) for a, b in zip(tc["color"], rc["color"]))
            score = cdist + coldist * 0.5
            if score < best_score:
                best_score, best_i = score, i
        if best_i is not None and best_score < 90:
            used.add(best_i)
        else:
            lines.append(
                f"MISSING/OFF: target has {tc['hex']} region, size {tc['w']}x{tc['h']}"
                f" at center ({tc['cx']},{tc['cy']}) with no good match in your render"
            )
    for i, rc in enumerate(render_comps):
        if i not in used:
            lines.append(
                f"EXTRA: your render has an unmatched {rc['hex']} region, size "
                f"{rc['w']}x{rc['h']} at center ({rc['cx']},{rc['cy']}) not in target"
            )
    if not lines:
        return "All major regions matched well on color/position."
    return "\n".join(lines[:max_report])


def _make_diff_image(ctx, target_arr, render_arr):
    t = np.asarray(target_arr)[:, :, :3].astype(np.int16)
    r = np.asarray(render_arr)[:, :, :3].astype(np.int16)
    if t.shape != r.shape:
        return None
    diff = np.abs(t - r).sum(axis=2)
    diff = np.clip(diff, 0, 255).astype(np.uint8)
    heat = np.zeros_like(t, dtype=np.uint8)
    heat[:, :, 0] = diff  # bright red where target and render differ
    return ctx.save_image(heat)


def _extract(text):
    m = re.findall(r"<svg[\s\S]*?</svg>", text)
    if not m:
        raise ValueError("model reply contained no <svg> block")
    return m[-1]

"""Harness v2 — confidence-adaptive geometry grounding with a guaranteed-safe fallback.

Two fixes to gen001 (fitness 0.510, regressed below the 0.636 seed harness):

1. CATASTROPHIC-LOSS SAFETY NET. gen001's worst trace (p_layout-d0-s1009) had an
   already near-pixel-perfect draft SVG, but two LLM calls ran 2-3x longer than
   the documented per-call norm (164s/141s, 13k-18k output tokens for a trivial
   4-shape image) and the task ultimately returned NOTHING — 0.00 score, no
   output files at all. Likely cause: verbose/rambling LLM replies inflated
   cumulative wall-clock past an external timeout, wiping out a good in-progress
   result. Fix: (a) build a *free* procedural SVG straight from the numpy
   measurements before spending any LLM budget, so there's always a decent
   candidate banked immediately; (b) wrap every stage in narrow try/except so a
   late failure can never discard an earlier good result; (c) wrap the entire
   solve() in an outer try/except that always returns a valid SVG; (d) make
   every prompt explicitly short/terse (no explanation, word cap) to curb the
   verbosity that drove the runaway latency in the first place.

2. MEASUREMENT GROUNDING WAS ACTIVELY MISLEADING ON ORGANIC/SHADED IMAGES.
   gen001 dumped numeric bounding boxes as strict constraints regardless of how
   trustworthy the segmentation was. On flat-color synthetic layouts (stars)
   this was great. On emoji-style targets with soft shading it was harmful:
   background detection required a border-touching region to cover >25% of the
   canvas, which fails when the foreground nearly fills the frame (avocado ->
   totally wrong scale, a single shape drawn across the whole canvas); and
   literal bbox numbers pushed the model toward lazy axis-aligned <rect>s
   instead of the correct round/organic primitive (penguin body, hamster face
   both came out box-shaped). Fix: background is now detected robustly via the
   median color of the actual border pixels and *any* component within a color
   distance of it is excluded (works regardless of area/shape); a numeric
   "confidence" signal (fragment count + coverage of top components) decides
   whether facts are presented as strict constraints or soft hints; and prompts
   now explicitly tell the model to prefer <ellipse>/<path> for round or
   organic regions and reserve <rect> for genuinely rectangular ones, and to
   never let one shape cover the whole canvas unless the target itself does.

Budget: <=3 llm calls, <=3 feedback calls, ~7-9 renders/images (all <=limits).
"""

import re
import math

import numpy as np


def solve(task, ctx):
    target = task["target_png"]
    instruction = task["instruction"]
    fallback_svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 256 256">'
        '<rect width="256" height="256" fill="#ffffff"/></svg>'
    )
    try:
        return _solve(task, ctx, target, instruction, fallback_svg)
    except Exception as e:
        try:
            ctx.log(f"fatal error, returning fallback: {e}")
        except Exception:
            pass
        return fallback_svg


def _solve(task, ctx, target, instruction, fallback_svg):
    # ---- 1. Programmatic geometric analysis of target (no llm cost) ----
    target_arr = None
    comps, bg_hex, confident, facts = [], "#ffffff", False, ""
    try:
        target_arr = ctx.load_image(target)
        comps, bg_hex, confident = _analyze_array(target_arr)
        facts = _format_components(comps, bg_hex, confident)
        if comps:
            # Free, instant safety-net candidate built with zero LLM calls.
            fallback_svg = _procedural_svg(comps, bg_hex)
    except Exception as e:
        ctx.log(f"analysis failed: {e}")

    best_svg = fallback_svg
    best = {"score": -1.0, "critique": ""}

    # ---- 2. Draft SVG, grounded in measurements (confidence-adaptive) ----
    try:
        prompt = _draft_prompt(instruction, facts, confident)
        reply = ctx.llm(prompt, images=[target])
        cand = _extract(reply)
        fb = ctx.feedback(cand)
        ctx.log(f"draft score {fb['score']:.3f}")
        if fb["score"] > best["score"]:
            best, best_svg = fb, cand
    except Exception as e:
        ctx.log(f"draft failed/budget: {e}")

    # ---- 3. Feedback-guided revisions with diff-heatmap + component diff ----
    for i in range(2):
        if best["score"] >= 0.90:
            break
        try:
            png, err = ctx.render(best_svg)
            img_args = [target]
            mismatch_report = ""
            if png:
                try:
                    render_arr = ctx.load_image(png)
                    diff_path = _make_diff_image(ctx, target_arr, render_arr)
                    if diff_path:
                        img_args.append(diff_path)
                    if comps:
                        render_comps, _, _ = _analyze_array(render_arr)
                        mismatch_report = _compare_components(comps, render_comps)
                except Exception as e:
                    ctx.log(f"diff build failed: {e}")

            prompt = _revise_prompt(
                best["critique"], mismatch_report, facts, confident, best_svg
            )
            reply = ctx.llm(prompt, images=img_args)
            cand = _extract(reply)
            fb = ctx.feedback(cand)
            ctx.log(f"revision {i + 1} score {fb['score']:.3f}")
            if fb["score"] > best["score"]:
                gain = fb["score"] - best["score"]
                best, best_svg = fb, cand
                if gain < 0.02:
                    break  # diminishing returns: stop spending calls/time
        except Exception as e:
            ctx.log(f"revision {i + 1} failed/budget: {e}")
            break

    return best_svg


# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------

_BREVITY = (
    "Reply with ONLY the complete SVG code (viewBox 0 0 256 256) — no "
    "explanation, no markdown fences, no comments, no reasoning text. Keep "
    "the reply short and direct."
)

_SHAPE_RULE = (
    "Use the primitive that matches each region's true shape: <ellipse> or "
    "<path> for round/organic/curved regions (faces, bodies, ears, petals, "
    "blobs), <polygon>/<path> for angular shapes (stars, triangles), and "
    "<rect> ONLY for parts that are genuinely rectangular. Never let a single "
    "shape cover the whole canvas unless the target itself is a solid block "
    "of that color."
)


def _draft_prompt(instruction, facts, confident):
    if facts and confident:
        grounding = (
            f"A computer-vision pass measured the target's distinct flat-color "
            f"regions (background + numbered shapes, largest first, pixel "
            f"coords):\n\n{facts}\n\n"
            f"These measurements are reliable — use them as your primary guide "
            f"for each shape's position and size. Look at the image for exact "
            f"outline shape, rotation/tilt and fine detail the numbers can't "
            f"capture. Match colors to the hex values given."
        )
    elif facts:
        grounding = (
            f"A rough computer-vision pass estimated color regions, but this "
            f"image has soft shading/gradients so the numbers are only "
            f"approximate hints, not exact:\n\n{facts}\n\n"
            f"Rely mainly on what you SEE in the image for accurate shape, "
            f"position, size and color — treat the numbers above as a loose "
            f"sanity check only, not literal bounding boxes to copy."
        )
    else:
        grounding = (
            "Look at the target image and write SVG that reproduces it as "
            "closely as possible, matching every shape's position, size, "
            "color and count."
        )
    return f"{instruction}\n\n{grounding}\n\n{_SHAPE_RULE}\n\n{_BREVITY}"


def _revise_prompt(critique, mismatch_report, facts, confident, svg):
    parts = [
        "Improve this SVG so it matches the TARGET image more closely.",
        "Images given, in order: TARGET, then a DIFF HEATMAP (bright red = "
        "pixels that don't match yet).",
        f"Reviewer feedback: {critique}",
    ]
    if mismatch_report:
        parts.append(f"Region-level mismatch report (target vs your render):\n{mismatch_report}")
    if facts and confident:
        parts.append(f"Target region measurements (pixel coords, reliable):\n{facts}")
    parts.append(f"Current SVG:\n{svg}")
    parts.append(
        "Fix the mismatched/missing/extra regions shown above — correct "
        "their shape, position, size and color. Do not add elements not "
        f"present in the target. {_SHAPE_RULE}"
    )
    parts.append(_BREVITY)
    return "\n\n".join(parts)


# ---------------------------------------------------------------------------
# Geometric analysis helpers
# ---------------------------------------------------------------------------

def _cdist(a, b):
    return sum(abs(int(x) - int(y)) for x, y in zip(a, b))


def _analyze_array(arr, max_components=8, min_area_frac=0.006, bg_thresh=42):
    """Connected-component analysis of flat-color regions.

    Background is identified robustly as the median color of the actual
    border pixels; any component whose color is close to it is excluded
    regardless of size/shape/border-touching (fixes cases where the
    foreground nearly fills the frame and only thin background slivers
    remain). Returns (components largest-first, bg hex, confidence flag).
    confidence is True when the segmentation looks clean (few fragments,
    high area coverage by the top components) — i.e. safe to treat the
    numbers as reliable rather than noisy/over-fragmented.
    """
    arr = np.asarray(arr)[:, :, :3].astype(np.int32)
    h, w = arr.shape[:2]
    min_area = max(16, int(min_area_frac * h * w))

    border = np.concatenate(
        [arr[0, :, :], arr[-1, :, :], arr[:, 0, :], arr[:, -1, :]], axis=0
    )
    bg_color = tuple(int(v) for v in np.median(border, axis=0))

    q = arr // 32  # 8 buckets per channel
    label = q[:, :, 0] * 64 + q[:, :, 1] * 8 + q[:, :, 2]

    visited = np.zeros((h, w), dtype=bool)
    raw = []
    for y0 in range(h):
        row_lbl = label[y0]
        row_vis = visited[y0]
        for x0 in range(w):
            if row_vis[x0]:
                continue
            lbl = row_lbl[x0]
            stack = [(y0, x0)]
            visited[y0, x0] = True
            minx = maxx = x0
            miny = maxy = y0
            sx = sy = 0
            area = 0
            while stack:
                y, x = stack.pop()
                area += 1
                sx += x
                sy += y
                if x < minx: minx = x
                if x > maxx: maxx = x
                if y < miny: miny = y
                if y > maxy: maxy = y
                if y > 0 and not visited[y - 1, x] and label[y - 1, x] == lbl:
                    visited[y - 1, x] = True
                    stack.append((y - 1, x))
                if y < h - 1 and not visited[y + 1, x] and label[y + 1, x] == lbl:
                    visited[y + 1, x] = True
                    stack.append((y + 1, x))
                if x > 0 and not visited[y, x - 1] and label[y, x - 1] == lbl:
                    visited[y, x - 1] = True
                    stack.append((y, x - 1))
                if x < w - 1 and not visited[y, x + 1] and label[y, x + 1] == lbl:
                    visited[y, x + 1] = True
                    stack.append((y, x + 1))
            if area < min_area:
                continue
            cy_, cx_ = int(round(sy / area)), int(round(sx / area))
            color = tuple(int(v) for v in arr[cy_, cx_])
            if _cdist(color, bg_color) < bg_thresh:
                continue  # background-colored fragment, skip regardless of shape
            raw.append({
                "x0": minx, "y0": miny, "x1": maxx, "y1": maxy,
                "w": maxx - minx + 1, "h": maxy - miny + 1,
                "cx": round(sx / area, 1), "cy": round(sy / area, 1),
                "area": area, "color": color, "hex": "#%02x%02x%02x" % color,
            })

    fragment_count = len(raw)
    raw.sort(key=lambda c: -c["area"])
    kept = raw[:max_components]
    coverage = sum(c["area"] for c in kept) / float(h * w) if kept else 0.0
    confident = fragment_count <= 12 and coverage >= 0.5

    bg_hex = "#%02x%02x%02x" % bg_color
    return kept, bg_hex, confident


def _format_components(comps, bg_hex, confident):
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
    if target_arr is None:
        return None
    t = np.asarray(target_arr)[:, :, :3].astype(np.int16)
    r = np.asarray(render_arr)[:, :, :3].astype(np.int16)
    if t.shape != r.shape:
        return None
    diff = np.abs(t - r).sum(axis=2)
    diff = np.clip(diff, 0, 255).astype(np.uint8)
    heat = np.zeros_like(t, dtype=np.uint8)
    heat[:, :, 0] = diff  # bright red where target and render differ
    return ctx.save_image(heat)


def _procedural_svg(comps, bg_hex):
    """Zero-LLM-cost baseline SVG built directly from measurements — a
    guaranteed-safe candidate that's always available even if every LLM
    call fails, times out, or returns unparsable output."""
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 256 256">',
        f'<rect width="256" height="256" fill="{bg_hex}"/>',
    ]
    for c in comps:
        rx = max(2.0, c["w"] / 2.0)
        ry = max(2.0, c["h"] / 2.0)
        parts.append(
            f'<ellipse cx="{c["cx"]:.1f}" cy="{c["cy"]:.1f}" rx="{rx:.1f}" '
            f'ry="{ry:.1f}" fill="{c["hex"]}"/>'
        )
    parts.append("</svg>")
    return "".join(parts)


def _extract(text):
    m = re.findall(r"<svg[\s\S]*?</svg>", text)
    if not m:
        raise ValueError("model reply contained no <svg> block")
    return m[-1]

"""Harness v2 -- layout-precise grounding: deterministic bbox auto-fit +
shape-orientation analysis, on top of v1's crash-safe pixel-grounded loop.

Diagnosis from gen001-c1 val traces (read target.png vs final.png for
emoji-1f427 penguin, emoji-1f951 avocado, emoji-1f439 hamster,
p_basic-d1-s1008 pattern):
  Every low-scoring trace's JUDGE sub-scores show "layout" as the clear
  outlier -- far below content/color/detail (e.g. penguin: content 6 color
  8 detail 6 but layout 3; avocado: content 7 color 7 detail 5 but layout
  3; pattern: content 9 detail 7 but layout 6). Visually this is one
  concrete, recurring, MECHANICAL failure, not an aesthetic one:
    - hamster & penguin: the candidate draws the right subject/colors but
      at the wrong SCALE and CROP -- zoomed in too far so ears/flippers/feet
      are cut off by the canvas edge, with little to no background margin
      left, whereas the target has the whole subject comfortably inset.
    - avocado: candidate draws a perfectly symmetric circle where the
      target is a tilted, asymmetric teardrop -- an orientation error.
    - pattern: triangle sub-shapes point the wrong way / are rotated
      relative to target -- again an orientation error on individual
      elements, not a count or color error (v1's connected-component
      analysis already fixed count/color).
  v1 already gives the model a ground-truth shape inventory (count, bbox,
  color per region) but (a) never states the OVERALL subject framing
  relative to the 256x256 canvas as a single explicit target, and (b) the
  LLM's freehand drawing does not reliably respect bbox numbers it's told
  in prose -- there's no closed-loop check that the candidate's own
  silhouette actually lands where it should.

Fix, in order of impact:
  A. NEW: deterministic, zero-extra-feedback-cost "auto-fit" pass. After
     every LLM-drafted candidate renders, measure its own content bounding
     box (via corner-sampled background subtraction, pure numpy) and
     compare to the target's content bbox measured the same way. If they
     disagree beyond a small tolerance, wrap the candidate's SVG body in a
     single <g transform="translate(..) scale(..)"> that maps the
     candidate's bbox onto the target's bbox, and re-render. This directly
     and mechanically fixes the crop/zoom framing failure seen in
     hamster/penguin without spending any of the scarce 3 feedback calls
     or 6 llm calls -- it only costs a couple of extra renders (budget was
     10/20 in v1, leaving ample headroom, and redundant re-loads of the
     target image are eliminated below to pay for it).
  B. NEW: per-shape orientation. The connected-component analysis now also
     reports each region's principal-axis angle and elongation (via image
     moments / eigen-decomposition of pixel coordinates), so tilted or
     rotated sub-parts (avocado silhouette, pattern triangles) are handed
     to the model as an explicit number instead of being eyeballed from
     the raster image alone.
  C. Efficiency pass to fund A/B within the same render/image budget: the
     target image (and, per revision iteration, the current-best render)
     are loaded into numpy ONCE and threaded through every consumer
     (fallback color, shape analysis, bbox measurement, diff overlay)
     instead of each helper independently re-loading them.
"""

import re
import math
import numpy as np


def solve(task, ctx):
    target = task["target_png"]
    instruction = task.get("instruction", "")

    target_arr = None
    try:
        target_arr = ctx.load_image(target)
    except Exception as e:
        ctx.log(f"target load failed: {e}")

    best_svg = _fallback_svg(target_arr)
    best_png = None
    best = {"score": -1.0, "critique": ""}

    shape_summary = ""
    target_bbox = None
    if target_arr is not None:
        try:
            target_bbox = _content_bbox(target_arr)
            shape_summary = _analyze_target(target_arr, target_bbox)
            ctx.log(f"shape analysis:\n{shape_summary}")
        except Exception as e:
            ctx.log(f"analysis failed (continuing without it): {e}")

    frame_note = ""
    if target_bbox:
        frame_note = (
            f"The subject must occupy canvas region x:{target_bbox['x0']}-"
            f"{target_bbox['x1']}, y:{target_bbox['y0']}-{target_bbox['y1']} "
            f"(canvas is 256x256, origin top-left). Match this framing "
            f"exactly -- same scale and margins; do not crop, zoom in, or "
            f"zoom out relative to this box.\n"
        )

    # ---- initial draft, grounded in the pixel-measured shape inventory ----
    try:
        draft_prompt = (
            f"{instruction}\n\n"
            f"Reproduce the attached target image as a single SVG "
            f"(viewBox 0 0 256 256).\n\n"
            f"{frame_note}"
            f"Automated pixel analysis of the target found these distinct "
            f"shapes/regions -- treat the COUNT, positions, colors and "
            f"angles as ground truth (do not add or omit shapes vs this "
            f"list; look at the image itself for exact outline/style):\n"
            f"{shape_summary}\n\n"
            f"Reply with ONLY the SVG code."
        )
        reply = ctx.llm(draft_prompt, images=[target])
        cand = _extract(reply)
        cand, png, err = _autofit(ctx, target_bbox, cand)
        if png:
            fb = ctx.feedback(cand)
            ctx.log(f"draft score {fb['score']:.3f}")
            if fb["score"] > best["score"]:
                best, best_svg, best_png = fb, cand, png
        else:
            ctx.log(f"draft render error: {err}")
    except Exception as e:
        ctx.log(f"draft stage failed: {e}")

    # ---- feedback-guided revisions with a magenta error-overlay aid ----
    for i in range(2):
        if best["score"] >= 0.95:
            break
        try:
            if best_png is not None:
                png = best_png
            else:
                png, err = ctx.render(best_svg)

            img_args = [target]
            diff_path = None
            if png:
                img_args.append(png)
                try:
                    render_arr = ctx.load_image(png)
                    diff_path = _make_diff_overlay(ctx, target_arr, render_arr)
                    if diff_path:
                        img_args.append(diff_path)
                except Exception as e:
                    ctx.log(f"diff overlay failed: {e}")

            note = (
                "Image 3 = ERROR MAP: magenta pixels mark where your render "
                "differs from the target; dim gray means already correct. "
                "Prioritize fixing the magenta regions.\n"
                if diff_path else ""
            )
            revise_prompt = (
                f"You are fixing an SVG reproduction of a target image.\n"
                f"Image 1 = TARGET. Image 2 = your current SVG rendered. "
                f"{note}\n"
                f"{frame_note}"
                f"Pixel-measured shape inventory of the TARGET (ground truth "
                f"count/positions/colors/angles):\n{shape_summary}\n\n"
                f"Reviewer critique of your current attempt:\n{best['critique']}\n\n"
                f"Current SVG:\n{best_svg}\n\n"
                f"Output the complete corrected SVG (viewBox 0 0 256 256). "
                f"Match the exact shape count, framing and fix the "
                f"highlighted error regions. Reply with ONLY the SVG code."
            )
            reply = ctx.llm(revise_prompt, images=img_args)
            cand = _extract(reply)
            cand, cpng, cerr = _autofit(ctx, target_bbox, cand)
            if cpng is None:
                ctx.log(f"revision {i + 1} render error: {cerr}")
                continue
            fb = ctx.feedback(cand)
            ctx.log(f"revision {i + 1} score {fb['score']:.3f}")
            if fb["score"] > best["score"]:
                best, best_svg, best_png = fb, cand, cpng
        except Exception as e:
            # Covers BudgetExceeded and any transient judge/llm error: stop
            # attempting further paid calls and return whatever is best so far.
            ctx.log(f"revision {i + 1} aborted: {e}")
            break

    return best_svg


# --------------------------------------------------------------------------

def _extract(text):
    m = re.findall(r"<svg[\s\S]*?</svg>", text)
    if not m:
        raise ValueError("model reply contained no <svg> block")
    return m[-1]


def _fallback_svg(target_arr):
    """Absolute last resort: always-valid flat-color SVG matching the
    target's average color, so solve() never returns nothing / crashes."""
    hexcol = "#cccccc"
    try:
        if target_arr is not None:
            avg = target_arr.reshape(-1, target_arr.shape[-1])[:, :3].mean(axis=0)
            hexcol = "#%02x%02x%02x" % tuple(int(c) for c in avg)
    except Exception:
        pass
    return (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 256 256">'
        f'<rect width="256" height="256" fill="{hexcol}"/></svg>'
    )


# ---- geometry: background/content-bbox detection & auto-fit transform ----

def _bg_color(arr):
    """Robust background estimate: median color of small patches sampled
    from all four corners (assumes a roughly uniform background there,
    true for emoji/pattern/icon-style targets and renders alike)."""
    a = arr[:, :, :3]
    h, w = a.shape[:2]
    p = max(2, min(6, h // 8, w // 8))
    patches = [
        a[0:p, 0:p], a[0:p, w - p:w],
        a[h - p:h, 0:p], a[h - p:h, w - p:w],
    ]
    allc = np.concatenate([q.reshape(-1, 3) for q in patches], axis=0)
    return np.median(allc.astype(np.float64), axis=0)


def _content_bbox(arr, tol=34):
    """Bounding box of all pixels differing from the estimated background
    color by more than `tol` (summed abs diff over RGB). Returns None if
    no clear foreground content is found."""
    a = arr[:, :, :3].astype(np.int32)
    h, w = a.shape[:2]
    bg = _bg_color(arr)
    diff = np.abs(a - bg.reshape(1, 1, 3)).sum(axis=2)
    mask = diff > tol
    ys, xs = np.nonzero(mask)
    if len(ys) < 12:
        return None
    x0, x1, y0, y1 = int(xs.min()), int(xs.max()), int(ys.min()), int(ys.max())
    return {
        "x0": x0, "y0": y0, "x1": x1, "y1": y1,
        "cx": (x0 + x1) / 2.0, "cy": (y0 + y1) / 2.0,
        "w": x1 - x0 + 1, "h": y1 - y0 + 1, "img_w": w, "img_h": h,
    }


def _autofit_transform(cand_bbox, target_bbox):
    """Scale+translate that maps the candidate's own content bbox onto the
    target's content bbox, uniform scale (average of x/y ratios) so shapes
    aren't stretched -- this targets pure crop/zoom/pan framing errors."""
    if not cand_bbox or not target_bbox:
        return None
    cw, ch, tw, th = cand_bbox["w"], cand_bbox["h"], target_bbox["w"], target_bbox["h"]
    if cw < 6 or ch < 6 or tw < 6 or th < 6:
        return None
    iw, ih = cand_bbox["img_w"], cand_bbox["img_h"]
    if cw > iw - 4 and ch > ih - 4:
        # candidate bbox ~= whole canvas: background detection likely
        # failed (e.g. busy edge-to-edge art) -- don't risk a bad transform.
        return None
    s = (tw / cw + th / ch) / 2.0
    s = max(0.35, min(3.0, s))
    tx = target_bbox["cx"] - s * cand_bbox["cx"]
    ty = target_bbox["cy"] - s * cand_bbox["cy"]
    if abs(s - 1.0) < 0.06 and abs(tx) < 3 and abs(ty) < 3:
        return None
    return {"s": s, "tx": tx, "ty": ty}


def _apply_transform(svg, t):
    m = re.search(r"<svg[^>]*>", svg)
    if not m:
        return svg
    head = svg[:m.end()]
    tail = svg[m.end():]
    tail = re.sub(r"</svg>\s*$", "", tail, flags=re.IGNORECASE).rstrip()
    return (
        f'{head}<g transform="translate({t["tx"]:.2f},{t["ty"]:.2f}) '
        f'scale({t["s"]:.4f})">{tail}</g></svg>'
    )


def _autofit(ctx, target_bbox, svg):
    """Render `svg`; if its content bbox disagrees with the target's,
    apply a deterministic corrective transform and re-render. Always
    returns (svg_to_use, png_path_or_None, err). Fails soft: any problem
    just returns the original render untouched."""
    png, err = ctx.render(svg)
    if not png or target_bbox is None:
        return svg, png, err
    try:
        cand_arr = ctx.load_image(png)
        cand_bbox = _content_bbox(cand_arr)
        t = _autofit_transform(cand_bbox, target_bbox)
        if t is None:
            return svg, png, err
        new_svg = _apply_transform(svg, t)
        new_png, new_err = ctx.render(new_svg)
        if new_png:
            return new_svg, new_png, new_err
    except Exception:
        pass
    return svg, png, err


# ---- shape inventory: connected components + color + orientation ----

def _connected_components(mask, min_area=6):
    """4-connected BFS labelling of a boolean HxW mask. Only walks
    foreground pixels (via np.nonzero), so it stays fast even at 256x256."""
    h, w = mask.shape
    visited = np.zeros((h, w), dtype=bool)
    comps = []
    ys_all, xs_all = np.nonzero(mask)
    for y0, x0 in zip(ys_all.tolist(), xs_all.tolist()):
        if visited[y0, x0]:
            continue
        stack = [(y0, x0)]
        visited[y0, x0] = True
        ys = []
        xs = []
        while stack:
            cy, cx = stack.pop()
            ys.append(cy)
            xs.append(cx)
            if cy > 0 and mask[cy - 1, cx] and not visited[cy - 1, cx]:
                visited[cy - 1, cx] = True
                stack.append((cy - 1, cx))
            if cy < h - 1 and mask[cy + 1, cx] and not visited[cy + 1, cx]:
                visited[cy + 1, cx] = True
                stack.append((cy + 1, cx))
            if cx > 0 and mask[cy, cx - 1] and not visited[cy, cx - 1]:
                visited[cy, cx - 1] = True
                stack.append((cy, cx - 1))
            if cx < w - 1 and mask[cy, cx + 1] and not visited[cy, cx + 1]:
                visited[cy, cx + 1] = True
                stack.append((cy, cx + 1))
        if len(ys) >= min_area:
            comps.append((ys, xs))
    return comps


def _orientation(ys, xs):
    """Principal-axis angle (degrees, 0=horizontal) and elongation ratio
    of a pixel blob via eigen-decomposition of its coordinate covariance.
    Returns (None, None) if the shape is too small/round to matter."""
    if len(ys) < 20:
        return None, None
    try:
        pts = np.stack([np.asarray(xs, dtype=np.float64),
                         np.asarray(ys, dtype=np.float64)])
        cov = np.cov(pts)
        evals, evecs = np.linalg.eigh(cov)
        major = evecs[:, int(np.argmax(evals))]
        angle = math.degrees(math.atan2(major[1], major[0])) % 180.0
        lo = max(float(evals.min()), 1e-6)
        elong = math.sqrt(float(evals.max()) / lo)
        return angle, elong
    except Exception:
        return None, None


def _analyze_target(target_arr, target_bbox):
    """Programmatic shape inventory of the target image: for each of the
    top dominant colors (excluding an obvious background), find connected
    regions of that color and report count/bbox/center/color/orientation
    for every distinct region. Exact element count fixes miscounted
    repeated shapes (pattern-style); orientation/elongation flags tilted
    or rotated sub-parts (avocado silhouette, pattern triangles); overall
    bbox anchors the whole-subject framing/scale."""
    arr = target_arr[:, :, :3].astype(np.int32)
    h, w = arr.shape[:2]
    total = h * w

    quant = (arr // 24) * 24
    flat = quant.reshape(-1, 3)
    colors, counts = np.unique(flat, axis=0, return_counts=True)
    order = np.argsort(-counts)

    shapes = []
    bg_hex = None
    used = 0
    for rank, ci in enumerate(order):
        if used >= 8:
            break
        cnt = int(counts[ci])
        col = colors[ci]
        frac = cnt / total
        if rank == 0 and frac > 0.35:
            bg_hex = "#%02x%02x%02x" % tuple(int(c) for c in col)
            continue
        if cnt < 6:
            continue
        mask = np.all(np.abs(arr - col.reshape(1, 1, 3)) <= 20, axis=2)
        comps = _connected_components(mask, min_area=6)
        for ys, xs in comps:
            y0, y1, x0, x1 = min(ys), max(ys), min(xs), max(xs)
            cy = round(sum(ys) / len(ys))
            cx = round(sum(xs) / len(xs))
            realcol = arr[ys, xs].mean(axis=0).astype(int)
            hexcol = "#%02x%02x%02x" % tuple(int(c) for c in realcol)
            angle, elong = _orientation(ys, xs)
            shapes.append(
                {
                    "area": len(ys),
                    "bbox": (int(x0), int(y0), int(x1), int(y1)),
                    "center": (int(cx), int(cy)),
                    "color": hexcol,
                    "angle": angle,
                    "elong": elong,
                }
            )
        used += 1

    shapes.sort(key=lambda s: -s["area"])

    lines = []
    if target_bbox:
        lines.append(
            f"overall subject bbox(x0,y0,x1,y1)="
            f"({target_bbox['x0']},{target_bbox['y0']},{target_bbox['x1']},"
            f"{target_bbox['y1']}) center=({target_bbox['cx']:.0f},"
            f"{target_bbox['cy']:.0f}) size={target_bbox['w']}x{target_bbox['h']} "
            f"on a 256x256 canvas -- fit the whole drawing to this box, no more/less"
        )
    if bg_hex:
        lines.append(f"background~={bg_hex}")
    lines.append(f"{len(shapes)} distinct foreground shape(s) detected:")
    for i, s in enumerate(shapes[:18]):
        extra = ""
        if s["angle"] is not None and s["elong"] and s["elong"] > 1.3:
            extra = f" angle~={s['angle']:.0f}deg(0=horizontal) elongation={s['elong']:.2f}x"
        lines.append(
            f"  #{i + 1} color={s['color']} area={s['area']}px "
            f"bbox(x0,y0,x1,y1)={s['bbox']} center={s['center']}{extra}"
        )
    if len(shapes) > 18:
        lines.append(f"  ... plus {len(shapes) - 18} smaller shape(s) omitted")
    return "\n".join(lines)


def _make_diff_overlay(ctx, target_arr, render_arr):
    """Build a magenta-on-dim-gray error map: magenta where the render
    disagrees with the target, dim grayscale target elsewhere. Lets the
    model localize errors spatially instead of only reading prose critique."""
    if target_arr is None:
        return None
    t = target_arr[:, :, :3].astype(np.int16)
    r = render_arr[:, :, :3].astype(np.int16)
    if t.shape != r.shape:
        return None
    diff = np.abs(t - r).sum(axis=2)
    mask = diff > 45
    gray = t.mean(axis=2).astype(np.float32)
    base = np.stack([gray, gray, gray], axis=2)
    base = (base * 0.45 + 40.0).clip(0, 255).astype(np.uint8)
    out = base.copy()
    out[mask] = np.array([255, 0, 255], dtype=np.uint8)
    return ctx.save_image(out)

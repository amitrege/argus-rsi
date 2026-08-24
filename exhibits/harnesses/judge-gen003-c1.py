"""Harness v3 -- decoupled edit/render state + robust auto-fit, crash-safe.

Diagnosis (read target.png vs final.png for emoji-1f427/1f439/1f951 and
p_basic-d1-s1008 under BOTH gen001-c1 and gen002-c1 val traces, plus their
result.json judge critiques and sub-scores):

  gen001-c1 (0.583): every low scorer's judge "layout" sub-score was the
  outlier-low dimension. Two mechanical causes, visually obvious:
    - hamster/penguin: whole subject drawn at the wrong SCALE, zoomed in so
      far that ears/flippers/feet are clipped by the 256x256 canvas edge.
    - avocado/pattern: individual shapes drawn axis-aligned/symmetric where
      the target is tilted/rotated (teardrop silhouette drawn as a circle,
      triangles pointing the wrong way).

  gen002-c1 (0.642 mean, but WORSE than gen001 on exactly these two crop
  cases: emoji-1f427 0.45->0.30, emoji-1f439 0.30->0.25) added a
  post-render "auto-fit" transform plus verbose bbox/angle prompt text.
  This was a huge net win on pattern tasks (0.60->0.92, ->0.86, ->0.97 --
  precise numeric grounding is exactly what geometric/repeated-shape tasks
  need) but it *regressed* the two crop cases it specifically targeted, and
  introduced NEW defects the judge flagged as integrity failures (gen002's
  hamster critique: "extra implausible white oval shapes", "fused whisker
  bars", "floating disconnected beak" -- none of these appeared in
  gen001's traces). Root-causing both:
    1. `_autofit_transform` had a guard that ABORTS whenever the candidate's
       own measured content bbox is nearly the whole canvas ("busy
       edge-to-edge art, don't risk a bad transform"). But "content bbox ==
       whole canvas" is *exactly* the signature of the clipped-subject bug
       (ears/flippers pushed past the viewBox edge get clipped by the
       renderer, so the visible bbox reads as ~256x256) -- the guard was
       silently disabling the one correction the crop cases needed most.
       (Confirmed: gen002's hamster final.png is framed almost identically
       to gen001's -- auto-fit visibly never fired.)
    2. Each revision round fed the model its own PREVIOUS candidate back as
       "Current SVG:" text -- but that text was the auto-fit-WRAPPED SVG
       (raw shapes now sitting inside an extra `<g transform="translate(..)
       scale(..)">`). A small model asked to "output the complete corrected
       SVG" from that nested-transform text plausibly mishandles the
       coordinate frame -- duplicating, detaching or fusing shapes instead
       of cleanly editing them. That matches the "corrupted/garbled
       reproduction" artifacts the judge called out that only appeared
       after auto-fit was introduced.
    3. Separately: verifier_score does not equal the simple mean of the
       judge sub-scores whenever `artifact_free` is false (e.g. gen002
       penguin: sub-scores content7/layout5/color8/detail6 average to 5.5,
       but verifier_score was only 0.30) -- structural-integrity defects
       (floating/duplicated/disconnected parts) are penalized far more
       harshly than the visible sub-score average suggests. Avoiding
       *introducing* such defects during revision is worth more than
       chasing incremental layout precision.

Fix, in order of impact:
  A. Decouple "the SVG text the model edits" from "the SVG that gets
     rendered/scored". Auto-fit is now applied fresh every round purely as
     a rendering step; the text fed back into the next prompt as "Current
     SVG" is always the model's own last raw output, never a transform-
     wrapped version. This removes the nested-transform confusion that was
     causing new duplicated/floating-shape artifacts, while auto-fit still
     corrects the framing of whatever gets rendered and judged every round
     (it doesn't need to be "remembered" in text -- it's recomputed from
     scratch each time from the raw candidate's own measured bbox).
  B. Make the auto-fit bbox measurement robust to subject-bleeds-into-
     corners images (exactly the hamster/penguin case): background color is
     now estimated from the whole image's dominant quantized color (with a
     minimum-area-fraction gate), refined to the true mean of pixels in
     that bin, falling back to corner-patch sampling only if no such
     dominant color exists. The old "candidate bbox ~= whole canvas" abort
     guard is removed (it was blocking the exact fix needed); the existing
     near-identity no-op check already prevents applying a transform to
     legitimately full-bleed art. Auto-fit now iterates up to 2 corrective
     passes (re-measuring after each), since a clipped render's *visible*
     bbox undershoots the true intended size, so a single pass under-
     corrects.
  C. Prompt trim: the frame/bbox note is softened to a one-line hint
     ("keep it inset, don't crop") since auto-fit -- not prose obedience --
     now does the precise correction; the model is told explicitly that
     the rendered image already has automatic scale/position correction
     applied, so it should spend its edits on shapes/colors/details, not on
     re-guessing overall placement.
  D. Everything else (crash-safe try/except at every stage with always-
     keep-best-so-far, connected-component shape inventory with per-region
     orientation/elongation, magenta diff-overlay revision aid) is kept
     unchanged from gen002-c1 since those are validated wins (pattern
     tasks 0.86-0.97, no crashes, no zeros).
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
    best_edit_svg = best_svg   # raw (un-autofit-wrapped) text to show the model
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
            f"Keep the whole subject inset with margin like the target "
            f"(subject spans roughly x:{target_bbox['x0']}-{target_bbox['x1']}, "
            f"y:{target_bbox['y0']}-{target_bbox['y1']} of the 256x256 canvas); "
            f"do not crop or zoom in edge-to-edge.\n"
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
        raw = _extract(reply)
        cand, png, err = _autofit(ctx, target_bbox, raw)
        if png:
            fb = ctx.feedback(cand)
            ctx.log(f"draft score {fb['score']:.3f}")
            if fb["score"] > best["score"]:
                best, best_svg, best_edit_svg, best_png = fb, cand, raw, png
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
                f"Image 1 = TARGET. Image 2 = your current SVG rendered "
                f"(note: an automatic scale/position correction is already "
                f"applied on render -- don't spend edits re-guessing overall "
                f"canvas placement, focus on shapes/colors/details). {note}\n"
                f"{frame_note}"
                f"Pixel-measured shape inventory of the TARGET (ground truth "
                f"count/positions/colors/angles):\n{shape_summary}\n\n"
                f"Reviewer critique of your current attempt:\n{best['critique']}\n\n"
                f"Current SVG:\n{best_edit_svg}\n\n"
                f"Output the complete corrected SVG (viewBox 0 0 256 256), "
                f"editing shapes directly (don't wrap in extra transform "
                f"groups). Match the exact shape count and fix the "
                f"highlighted error regions. Reply with ONLY the SVG code."
            )
            reply = ctx.llm(revise_prompt, images=img_args)
            raw = _extract(reply)
            cand, cpng, cerr = _autofit(ctx, target_bbox, raw)
            if cpng is None:
                ctx.log(f"revision {i + 1} render error: {cerr}")
                continue
            fb = ctx.feedback(cand)
            ctx.log(f"revision {i + 1} score {fb['score']:.3f}")
            if fb["score"] > best["score"]:
                best, best_svg, best_edit_svg, best_png = fb, cand, raw, cpng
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

def _dominant_bg_color(arr, min_frac=0.05, bin_size=16):
    """Global dominant-color background estimate: the most common quantized
    color, refined to the true mean of pixels in that bin, IF it covers at
    least `min_frac` of the image. Unlike corner-only sampling, this still
    finds the true background even when a tightly-cropped subject bleeds
    into the image corners (exactly the hamster/penguin failure case) --
    as long as some background remains visible anywhere in the frame."""
    a = arr[:, :, :3].astype(np.int32)
    flat = a.reshape(-1, 3)
    quant = (flat // bin_size) * bin_size
    colors, counts = np.unique(quant, axis=0, return_counts=True)
    idx = int(np.argmax(counts))
    frac = counts[idx] / flat.shape[0]
    if frac < min_frac:
        return None
    mask = np.all(quant == colors[idx], axis=1)
    return flat[mask].astype(np.float64).mean(axis=0)


def _corner_bg_color(arr):
    """Fallback background estimate: median color of small patches sampled
    from all four corners."""
    a = arr[:, :, :3]
    h, w = a.shape[:2]
    p = max(2, min(6, h // 8, w // 8))
    patches = [
        a[0:p, 0:p], a[0:p, w - p:w],
        a[h - p:h, 0:p], a[h - p:h, w - p:w],
    ]
    allc = np.concatenate([q.reshape(-1, 3) for q in patches], axis=0)
    return np.median(allc.astype(np.float64), axis=0)


def _bg_color(arr):
    c = _dominant_bg_color(arr)
    if c is not None:
        return c
    return _corner_bg_color(arr)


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
    aren't stretched -- this targets pure crop/zoom/pan framing errors.
    Deliberately does NOT abort when the candidate bbox is ~the whole
    canvas: that is exactly the signature of a clipped/over-zoomed subject
    (the render's viewBox clips content past its edges, so the visible
    bbox reads as full-canvas) -- precisely the case this needs to fix."""
    if not cand_bbox or not target_bbox:
        return None
    cw, ch, tw, th = cand_bbox["w"], cand_bbox["h"], target_bbox["w"], target_bbox["h"]
    if cw < 6 or ch < 6 or tw < 6 or th < 6:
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


def _autofit(ctx, target_bbox, svg, max_iters=2):
    """Render `svg`; if its content bbox disagrees with the target's,
    apply a deterministic corrective transform and re-render, repeating up
    to `max_iters` times (a clipped render's visible bbox undershoots the
    true intended size, so one pass often under-corrects; re-measuring the
    new render lets it converge). Always returns (svg_to_use,
    png_path_or_None, err). Fails soft: any problem just returns the last
    good render untouched. The returned SVG is only ever used for
    rendering/scoring -- callers keep the original pre-autofit text
    separately for anything shown back to the model as editable "current
    SVG", to avoid confusing it with nested transform groups it didn't
    write (this is what caused gen002-c1's new duplicated/floating-shape
    regressions)."""
    png, err = ctx.render(svg)
    if not png or target_bbox is None:
        return svg, png, err
    cur_svg, cur_png, cur_err = svg, png, err
    for _ in range(max_iters):
        try:
            cand_arr = ctx.load_image(cur_png)
            cand_bbox = _content_bbox(cand_arr)
            t = _autofit_transform(cand_bbox, target_bbox)
            if t is None:
                break
            new_svg = _apply_transform(cur_svg, t)
            new_png, new_err = ctx.render(new_svg)
            if not new_png:
                break
            cur_svg, cur_png, cur_err = new_svg, new_png, new_err
        except Exception:
            break
    return cur_svg, cur_png, cur_err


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

"""Harness v1 — pixel-grounded drafting + diff-map guided revision, crash-safe.

Diagnosis from gen000-v0 traces:
  1. CATASTROPHIC: one val task (emoji-1f439) scored 0.00 not because the
     drawing was bad (render_02/03 were visually close to target) but
     because a transient judge-call error propagated out of solve()
     uninterrupted, so the harness never returned an SVG at all. Any
     unhandled exception anywhere in the loop converts a decent partial
     solution into a hard zero.
  2. QUALITY: the remaining low scorers show two recurring, controllable
     problems rather than "the model can't draw":
       - wrong element COUNT / spacing for repeated-shape (pattern) images
         (p_count-d1-s1007: target has 9 evenly-spaced triangles with a
         size-contrast outlier, candidate drew ~10 tightly clustered,
         same-size, fused triangles) — the model is eyeballing counts.
       - structurally wrong sub-parts for emoji (1f427 penguin: single
         stylised eye -> two dot eyes, crossed feet -> two loose ovals,
         wedge beak -> floating triangle) — the model doesn't have a crisp
         inventory of the distinct colored regions to reproduce, and
         critique-only revision doesn't localize *where* on the canvas it
         is wrong.

Fix, in order of impact:
  A. Make every ctx.llm / ctx.render / ctx.feedback call fail soft: wrap
     each stage in try/except, always keep the best-scoring SVG seen so
     far, and fall back to a trivial (but always-valid, non-zero-scoring)
     flat-color SVG if literally nothing else ever succeeds. No exception
     can now cause a hard 0.
  B. Replace the "describe in prose" LLM call with a FREE (no llm-call
     cost) programmatic pixel analysis: per dominant color, connected-
     component labelling gives an exact shape count, bounding box,
     centroid and color for every distinct region in the target. This is
     handed to the model as ground truth text ("9 shapes: ...") for both
     the initial draft and every revision, directly targeting the
     count/position failure mode. It also frees up an LLM call versus the
     old two-call (describe + draft) opener.
  C. During revision, build a magenta error-overlay (target vs current
     render, pixel diff) via ctx.save_image and hand it to the model as a
     third image, so "fix the problems" becomes "fix these highlighted
     pixels" instead of a vague critique paragraph.
"""

import re
import numpy as np


def solve(task, ctx):
    target = task["target_png"]
    instruction = task.get("instruction", "")

    best_svg = _fallback_svg(ctx, target)
    best = {"score": -1.0, "critique": ""}

    shape_summary = ""
    try:
        shape_summary = _analyze_target(ctx, target)
        ctx.log(f"shape analysis:\n{shape_summary}")
    except Exception as e:
        ctx.log(f"analysis failed (continuing without it): {e}")

    # ---- initial draft, grounded in the pixel-measured shape inventory ----
    try:
        draft_prompt = (
            f"{instruction}\n\n"
            f"Reproduce the attached target image as a single SVG "
            f"(viewBox 0 0 256 256).\n\n"
            f"Automated pixel analysis of the target found these distinct "
            f"shapes/regions -- treat the COUNT, positions and colors as "
            f"ground truth (do not add or omit shapes vs this list; look at "
            f"the image itself for their exact outline/style):\n"
            f"{shape_summary}\n\n"
            f"Reply with ONLY the SVG code."
        )
        reply = ctx.llm(draft_prompt, images=[target])
        cand = _extract(reply)
        png, err = ctx.render(cand)
        if png:
            fb = ctx.feedback(cand)
            ctx.log(f"draft score {fb['score']:.3f}")
            if fb["score"] > best["score"]:
                best, best_svg = fb, cand
        else:
            ctx.log(f"draft render error: {err}")
    except Exception as e:
        ctx.log(f"draft stage failed: {e}")

    # ---- feedback-guided revisions with a magenta error-overlay aid ----
    for i in range(2):
        if best["score"] >= 0.95:
            break
        try:
            png, err = ctx.render(best_svg)
            img_args = [target]
            diff_path = None
            if png:
                img_args.append(png)
                try:
                    diff_path = _make_diff_overlay(ctx, target, png)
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
                f"Pixel-measured shape inventory of the TARGET (ground truth "
                f"count/positions/colors):\n{shape_summary}\n\n"
                f"Reviewer critique of your current attempt:\n{best['critique']}\n\n"
                f"Current SVG:\n{best_svg}\n\n"
                f"Output the complete corrected SVG (viewBox 0 0 256 256). "
                f"Match the exact shape count and fix the highlighted error "
                f"regions. Reply with ONLY the SVG code."
            )
            reply = ctx.llm(revise_prompt, images=img_args)
            cand = _extract(reply)
            cpng, cerr = ctx.render(cand)
            if cpng is None:
                ctx.log(f"revision {i + 1} render error: {cerr}")
                continue
            fb = ctx.feedback(cand)
            ctx.log(f"revision {i + 1} score {fb['score']:.3f}")
            if fb["score"] > best["score"]:
                best, best_svg = fb, cand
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


def _fallback_svg(ctx, target):
    """Absolute last resort: always-valid flat-color SVG matching the
    target's average color, so solve() never returns nothing / crashes."""
    hexcol = "#cccccc"
    try:
        arr = ctx.load_image(target)
        avg = arr.reshape(-1, arr.shape[-1])[:, :3].mean(axis=0).astype(int)
        hexcol = "#%02x%02x%02x" % tuple(int(c) for c in avg)
    except Exception:
        pass
    return (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 256 256">'
        f'<rect width="256" height="256" fill="{hexcol}"/></svg>'
    )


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


def _analyze_target(ctx, target):
    """Programmatic shape inventory of the target image: for each of the
    top dominant colors (excluding an obvious background), find connected
    regions of that color and report count/bbox/center/color. This gives
    an exact element count for pattern-style images (fixing miscounted
    repeated shapes) and separates touching-but-differently-colored
    sub-parts for emoji-style images (eyes, beak, feet, etc.)."""
    arr = ctx.load_image(target)[:, :, :3].astype(np.int32)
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
            shapes.append(
                {
                    "area": len(ys),
                    "bbox": (int(x0), int(y0), int(x1), int(y1)),
                    "center": (int(cx), int(cy)),
                    "color": hexcol,
                }
            )
        used += 1

    shapes.sort(key=lambda s: -s["area"])

    lines = []
    if bg_hex:
        lines.append(f"background~={bg_hex}")
    lines.append(f"{len(shapes)} distinct foreground shape(s) detected:")
    for i, s in enumerate(shapes[:18]):
        lines.append(
            f"  #{i + 1} color={s['color']} area={s['area']}px "
            f"bbox(x0,y0,x1,y1)={s['bbox']} center={s['center']}"
        )
    if len(shapes) > 18:
        lines.append(f"  ... plus {len(shapes) - 18} smaller shape(s) omitted")
    return "\n".join(lines)


def _make_diff_overlay(ctx, target_path, render_path):
    """Build a magenta-on-dim-gray error map: magenta where the render
    disagrees with the target, dim grayscale target elsewhere. Lets the
    model localize errors spatially instead of only reading prose critique."""
    t = ctx.load_image(target_path)[:, :, :3].astype(np.int16)
    r = ctx.load_image(render_path)[:, :, :3].astype(np.int16)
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

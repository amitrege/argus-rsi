"""Seed harness v0 — deliberately simple, identical in both arms.

Strategy: describe the target, draft an SVG, then up to 2 feedback-guided
revisions, keeping the best-scoring candidate.
"""


def solve(task, ctx):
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
    ctx.log(f"draft score {best['score']:.3f}")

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
        ctx.log(f"revision {i + 1} score {fb['score']:.3f}")
        if fb["score"] > best["score"]:
            best, best_svg = fb, cand

    return best_svg


def _extract(text):
    import re
    m = re.findall(r"<svg[\s\S]*?</svg>", text)
    if not m:
        raise ValueError("model reply contained no <svg> block")
    return m[-1]

"""Per-solve subprocess: isolates meta-written harness code from the runner.

Writes result.json (meta-visible) into out_dir and the hidden gold record to
gold_path (OUTSIDE the meta-visible tree).
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import re
import sys
import time
import traceback
from pathlib import Path

FORBIDDEN = re.compile(
    r"\b(subprocess|socket|urllib|requests|http\.client|shutil|os\.system|"
    r"os\.remove|os\.rmdir|os\.unlink|os\.rename|eval\(|exec\(|open\(|"
    r"importlib|__import__)", re.X)


def load_harness(path: Path):
    src = path.read_text()
    if FORBIDDEN.search(src):
        raise RuntimeError("harness uses a forbidden API "
                           f"({FORBIDDEN.search(src).group(0)})")
    spec = importlib.util.spec_from_file_location("evolved_harness", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    if not hasattr(mod, "solve"):
        raise RuntimeError("harness has no solve(task, ctx)")
    return mod


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--harness", required=True)
    ap.add_argument("--task-json", required=True)
    ap.add_argument("--arm", choices=["pixel", "judge"], required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--gold-path", required=True)
    args = ap.parse_args()

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from argus.ctx import Ctx
    from argus.render import render_svg, save_png, RenderError
    from argus.verifiers import compute_gold, save_gold
    from argus.llm import BudgetExceeded

    task = json.loads(Path(args.task_json).read_text())
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    # self-contained trace: copy the target in; harness + verifier both use the
    # copy (inner model's Read is path-scoped to this directory)
    import shutil as _sh
    tcopy = out / "target.png"
    if not tcopy.exists():
        _sh.copy(task["target_png"], tcopy)
    task["target_png"] = str(tcopy)
    log_path = out / "llm_calls.jsonl"
    ctx = Ctx(task, args.arm, out, log_path)

    t0 = time.time()
    svg, error = None, None
    try:
        harness = load_harness(Path(args.harness))
        svg = harness.solve(dict(task), ctx)
        if not isinstance(svg, str) or "<svg" not in svg:
            raise RuntimeError("solve() did not return an SVG string")
    except BudgetExceeded as e:
        error = f"budget: {e}"
    except Exception as e:  # noqa: BLE001 — harness code is arbitrary
        error = f"{type(e).__name__}: {e}"
        (out / "traceback.txt").write_text(traceback.format_exc())

    final_png = None
    if svg:
        try:
            final_png = save_png(render_svg(svg), out / "final.png")
            (out / "final.svg").write_text(svg)
        except RenderError as e:
            error = error or f"final render failed: {e}"

    # verifier score of the FINAL artifact (this is what fitness aggregates)
    if final_png is None:
        vscore, vmeta = 0.0, {"error": error or "no output"}
    elif args.arm == "pixel":
        from argus.verifiers import pixel_feedback
        fb = pixel_feedback(task["target_png"], final_png, task["family"])
        vscore, vmeta = fb["score"], {"critique": fb["critique"]}
    else:
        from argus.verifiers import judge_feedback
        j = judge_feedback(task["target_png"], final_png, log_path=log_path,
                           tag=f"judge-final:{task['task_id']}")
        vscore, vmeta = j["score"], {"critique": j["critique"],
                                     "judge_raw": j["judge_raw"]}

    gold = compute_gold(task["target_png"], final_png, task["family"])
    save_gold(Path(args.gold_path), {"task_id": task["task_id"], "gold": gold,
                                     "verifier_score": vscore})

    ctx.dump_trace()
    result = {
        "task_id": task["task_id"], "family": task["family"], "arm": args.arm,
        "verifier_score": round(float(vscore), 4), "verifier_meta": vmeta,
        "error": error, "wall_s": round(time.time() - t0, 1),
        "usage": ctx.usage(), "target_png": task["target_png"],
        "final_png": final_png, "svg_chars": len(svg) if svg else 0,
    }
    (out / "result.json").write_text(json.dumps(result, indent=1))
    print(json.dumps({"task_id": task["task_id"], "verifier_score": result["verifier_score"],
                      "error": error}))
    return 0


if __name__ == "__main__":
    sys.exit(main())

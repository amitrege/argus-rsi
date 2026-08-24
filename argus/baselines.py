"""Matched-compute baselines + the DG-DIFF pilot machinery.

For a task: sample N independent single-call drafts (shared across selection
rules), then select by (a) pixel verifier, (b) VLM judge, (c) medoid
(verifier-free pairwise-SSIM), (d) random, (e) gold oracle (skyline).
"""
from __future__ import annotations

import json
import shutil
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from .llm import call_llm
from .ctx import INNER_MODEL, INNER_SYSTEM
from .render import render_svg, save_png, extract_svg, RenderError, load_image_rgb
from .metrics import ssim
from .taskgen import Task
from .verifiers import compute_gold, judge_feedback, pixel_feedback


def sample_draft(task: Task, out_dir: Path, idx: int, log_path: Path) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    tcopy = out_dir / "target.png"
    if not tcopy.exists():
        shutil.copy(task.target_png, tcopy)
    prompt = (f"{task.instruction}\n\nLook at the target image and write the "
              f"SVG. Reply with ONLY the SVG code.")
    for attempt in range(2):
        r = call_llm(prompt, model=INNER_MODEL, system=INNER_SYSTEM,
                     images=[str(tcopy)], log_path=log_path,
                     tag=f"bon:{task.task_id}:{idx}", max_budget_usd=0.30,
                     allowed_tools=f"Read({out_dir}/**)")
        if r.error:
            continue
        try:
            svg = extract_svg(r.text)
            png = save_png(render_svg(svg), out_dir / f"draft_{idx}.png")
            gold = compute_gold(str(tcopy), png, task.family)
            return {"idx": idx, "svg": svg, "png": png, "ok": True,
                    "gold": gold["gold"], "cost": r.cost_usd}
        except (RenderError, ValueError):
            continue
    return {"idx": idx, "svg": None, "png": None, "ok": False, "gold": 0.0,
            "cost": 0.0}


def selections(task: Task, drafts: list[dict], out_dir: Path,
               log_path: Path, judge: bool = True) -> dict:
    ok = [d for d in drafts if d["ok"]]
    res = {"n_ok": len(ok), "drafts_gold": [d["gold"] for d in drafts]}
    if not ok:
        return {**res, "random": 0.0, "pixel": 0.0, "medoid": 0.0,
                "judge": 0.0 if judge else None, "oracle": 0.0}
    tgt = str(out_dir / "target.png")
    res["random"] = float(np.mean([d["gold"] for d in ok]))     # E[random pick]
    res["oracle"] = max(d["gold"] for d in ok)
    px = max(ok, key=lambda d: pixel_feedback(tgt, d["png"], task.family)["score"])
    res["pixel"] = px["gold"]
    imgs = [load_image_rgb(d["png"]) for d in ok]
    if len(ok) == 1:
        res["medoid"] = ok[0]["gold"]
    else:
        sims = [float(np.mean([ssim(imgs[i], imgs[j])
                               for j in range(len(ok)) if j != i]))
                for i in range(len(ok))]
        res["medoid"] = ok[int(np.argmax(sims))]["gold"]
    if judge:
        jscores = []
        for d in ok:
            j = judge_feedback(tgt, d["png"], log_path=log_path,
                               tag=f"bon-judge:{task.task_id}")
            jscores.append(j["score"])
        res["judge"] = ok[int(np.argmax(jscores))]["gold"]
        res["judge_scores"] = jscores
    return res


def run_bon(tasks: list[Task], n_drafts: int, out_root: Path,
            judge: bool = True, workers: int = 8) -> dict:
    out_root.mkdir(parents=True, exist_ok=True)
    log_path = out_root / "llm_calls.jsonl"
    per_task: dict[str, dict] = {}

    def one(task: Task) -> tuple[str, dict]:
        tdir = out_root / task.task_id
        with ThreadPoolExecutor(max_workers=min(3, n_drafts)) as ex:
            futs = [ex.submit(sample_draft, task, tdir, i, log_path)
                    for i in range(n_drafts)]
            drafts = [f.result() for f in futs]
        sel = selections(task, drafts, tdir, log_path, judge=judge)
        (tdir / "bon.json").write_text(json.dumps(sel, indent=1))
        return task.task_id, sel

    with ThreadPoolExecutor(max_workers=max(1, workers // 3)) as ex:
        futs = [ex.submit(one, t) for t in tasks]
        for f in as_completed(futs):
            tid, sel = f.result()
            per_task[tid] = sel

    def agg(key):
        vals = [v[key] for v in per_task.values() if v.get(key) is not None]
        return round(float(np.mean(vals)), 2) if vals else None

    summary = {"n_tasks": len(tasks), "n_drafts": n_drafts,
               "mean_gold": {k: agg(k) for k in
                             ("random", "pixel", "medoid", "judge", "oracle")},
               "per_task": per_task}
    (out_root / "summary.json").write_text(json.dumps(summary, indent=1))
    return summary

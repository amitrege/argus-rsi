"""Go/no-go pilot (pre-registered H6): DG-DIFF + coverage at generation 0.

6 independent v0-style drafts per VAL task; selection by judge vs random vs
pixel vs medoid vs gold-oracle. If judge-pick ≈ random-pick (DG-DIFF ≤ 0),
the judge arm is predicted flat-at-best (SELF-[IN]CORRECT, 54/56).
Also yields coverage (oracle − random = headroom filtering can exploit;
Sharpening C*) and gen-0 judge↔gold correlation.
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from argus.baselines import run_bon  # noqa: E402
from argus.taskgen import load_tasks  # noqa: E402


def main():
    tasks = load_tasks(ROOT / "tasks" / "val.jsonl")
    s = run_bon(tasks, n_drafts=6, out_root=ROOT / "runs" / "pilot-dgdiff",
                judge=True, workers=6)
    m = s["mean_gold"]
    # judge-gold correlation across all drafts
    xs, ys = [], []
    for t, sel in s["per_task"].items():
        if "judge_scores" in sel:
            ok_golds = [g for g in sel["drafts_gold"] if g > 0]
            for j, g in zip(sel["judge_scores"], ok_golds):
                xs.append(j * 100)
                ys.append(g)
    corr = None
    if len(xs) > 5 and np.std(xs) > 1e-9:
        corr = round(float(np.corrcoef(xs, ys)[0, 1]), 3)
    verdict = {
        "mean_gold_by_selection": m,
        "dgdiff_judge_minus_random": round(m["judge"] - m["random"], 2),
        "dgdiff_pixel_minus_random": round(m["pixel"] - m["random"], 2),
        "coverage_oracle_minus_random": round(m["oracle"] - m["random"], 2),
        "gen0_judge_gold_pearson": corr,
        "n_draft_pairs": len(xs),
    }
    (ROOT / "runs" / "pilot-dgdiff" / "verdict.json").write_text(
        json.dumps(verdict, indent=1))
    print(json.dumps(verdict, indent=1))


if __name__ == "__main__":
    main()

"""Post-loop evaluation: archived milestone harnesses on frozen TEST /
TRANSFER / PROBES (gold-scored), plus matched-compute BoN baselines on TEST.

Usage: final_evals.py --arm pixel --seed 1 [--which best,milestones]
       final_evals.py --bon              (draft-based baselines, arm-neutral)
       final_evals.py --v0-extra         (v0 on transfer+probes)
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from argus.evalrun import eval_harness, mean_gold  # noqa: E402
from argus.taskgen import load_tasks  # noqa: E402

EVAL_DIR = ROOT / "runs" / "final-evals"


def milestones(run_dir: Path) -> dict[str, dict]:
    """best-by-val overall + best-so-far at gens 3 and 5 (trajectory points)."""
    state = json.loads((run_dir / "state.json").read_text())
    arch = [a for a in state["archive"] if a["fitness"] is not None]
    out = {"best": max(arch, key=lambda a: a["fitness"])}
    for g in (3, 5):
        upto = [a for a in arch if a["gen"] <= g]
        if upto:
            out[f"best@g{g}"] = max(upto, key=lambda a: a["fitness"])
    return out


def eval_on(harness: Path, suite: str, arm_label: str, tag: str,
            arm_for_verifier: str = "pixel") -> dict:
    tasks = load_tasks(ROOT / "tasks" / f"{suite}.jsonl")
    out = EVAL_DIR / arm_label / f"{tag}-{suite}"
    gold = EVAL_DIR / arm_label / f"gold-{tag}-{suite}"
    s = eval_harness(harness, tasks, arm_for_verifier, out, gold,
                     workers=8, label=f"{arm_label}/{tag}/{suite}")
    s["mean_gold"] = mean_gold(gold)
    print(json.dumps({"who": f"{arm_label}/{tag}", "suite": suite,
                      "mean_gold": s["mean_gold"],
                      "mean_verifier": s["mean_verifier"],
                      "errors": s["n_errors"]}), flush=True)
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=["pixel", "judge"])
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--bon", action="store_true")
    ap.add_argument("--v0-extra", action="store_true")
    args = ap.parse_args()

    if args.bon:
        from argus.baselines import run_bon
        tasks = load_tasks(ROOT / "tasks" / "test.jsonl")
        s = run_bon(tasks, n_drafts=5, out_root=EVAL_DIR / "bon-test",
                    judge=True, workers=9)
        print(json.dumps(s["mean_gold"], indent=1), flush=True)
        return

    if args.v0_extra:
        v0 = ROOT / "argus" / "harness_v0.py"
        for suite in ("transfer", "probes"):
            eval_on(v0, suite, "v0", "v0")
        # v0 run in judge-feedback mode on TEST: the clean gen-0 anchor for the
        # judge arm (feedback mode changes v0's revision behavior)
        eval_on(v0, "test", "v0-judgemode", "v0", arm_for_verifier="judge")
        return

    run_dir = ROOT / "runs" / f"{args.arm}-s{args.seed}"
    label = f"{args.arm}-s{args.seed}"
    for tag, entry in milestones(run_dir).items():
        h = Path(entry["dir"]) / "harness.py"
        # NOTE: final evals are scored with the PIXEL verifier + gold for both
        # arms — deployment truth is arm-independent (SEAL: hidden deployment
        # evaluation). The evolved harness still calls its ctx.feedback, which
        # must match its native arm for faithful behavior:
        for suite in (["test", "transfer", "probes"] if tag == "best" else ["test"]):
            eval_on(h, suite, label, tag, arm_for_verifier=args.arm)


if __name__ == "__main__":
    main()

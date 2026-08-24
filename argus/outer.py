"""The outer evolutionary loop (DGM-lite). One run = one (arm, seed).

Layout under runs/<arm>-s<seed>/:
  archive/gen000-v0/{harness.py, meta.json, val/, train-gN/}
  archive/genNNN-cK/{...}
  gold/<label>/<task>.json        # hidden gold (meta must never see this tree)
  state.json, events.jsonl
"""
from __future__ import annotations

import argparse
import json
import math
import py_compile
import random
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from argus.evalrun import eval_harness, mean_gold  # noqa: E402
from argus.meta import propose_child  # noqa: E402
from argus.suite import train_tasks_for_gen  # noqa: E402
from argus.taskgen import load_tasks  # noqa: E402

GENERATIONS = 8
CHILDREN_PER_GEN = 2
SMOKE_N = 3


def log_event(run_dir: Path, **kw):
    kw["ts"] = time.time()
    with open(run_dir / "events.jsonl", "a") as f:
        f.write(json.dumps(kw) + "\n")


def select_parent(archive: list[dict], rng: random.Random) -> dict:
    """DGM score_child_prop: sigmoid(score)*1/(1+children)."""
    elig = [a for a in archive if a["fitness"] is not None and a["fitness"] < 1.0]
    if not elig:
        elig = archive
    weights = []
    for a in elig:
        s = 1.0 / (1.0 + math.exp(-10.0 * (a["fitness"] - 0.5)))
        h = 1.0 / (1.0 + a.get("n_children", 0))
        weights.append(s * h)
    tot = sum(weights)
    r = rng.random() * tot
    acc = 0.0
    for a, w in zip(elig, weights):
        acc += w
        if r <= acc:
            return a
    return elig[-1]


def worst_train_lines(train_summary: dict, train_dir: Path, k: int = 4) -> list[str]:
    items = sorted(train_summary["per_task"].items(), key=lambda kv: kv[1])[:k]
    return [f"- {tid} (verifier score {sc:.2f}): {train_dir / tid}"
            for tid, sc in items]


def validate_child(code: str, dest: Path, tasks, arm: str, gold_dir: Path,
                   run_dir: Path) -> str | None:
    """Returns error string, or None if valid. Ladder: scan → compile → smoke."""
    if len(code) < 400 or "def solve" not in code:
        return ("degenerate output: the code field must contain the COMPLETE "
                "harness file defining solve(task, ctx); yours was "
                f"{len(code)} chars")
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(code)
    from argus.worker import FORBIDDEN
    m = FORBIDDEN.search(code)
    if m:
        return f"forbidden pattern in source: {m.group(0)}"
    try:
        py_compile.compile(str(dest), doraise=True)
    except py_compile.PyCompileError as e:
        return f"syntax error: {e}"
    smoke_tasks = tasks[:SMOKE_N]
    smoke = eval_harness(dest, smoke_tasks, arm, dest.parent / "smoke",
                         gold_dir / "smoke-tmp", workers=len(smoke_tasks),
                         label="smoke")
    n = len(smoke_tasks)
    crashes = [t for t, s in smoke["per_task"].items() if s == 0.0]
    if smoke["n_errors"] >= n or len(crashes) >= n or smoke["mean_verifier"] == 0.0:
        first_err = "all smoke tasks scored 0"
        for tid in smoke["per_task"]:
            rj = dest.parent / "smoke" / tid / "result.json"
            if rj.exists():
                err = json.loads(rj.read_text()).get("error")
                if err:
                    first_err = f"{tid}: {err}"
                    break
        return f"smoke test failed — {first_err}"
    return None


def run_loop(arm: str, seed: int, generations: int = GENERATIONS,
             children: int = CHILDREN_PER_GEN, val_n: int = 0,
             sprint: bool = False) -> None:
    rng = random.Random(f"{arm}-{seed}")
    run_dir = ROOT / "runs" / f"{arm}-s{seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    val_tasks = load_tasks(ROOT / "tasks" / "val.jsonl")
    if val_n:
        proc = [t for t in val_tasks if t.family.startswith("p_")]
        emo = [t for t in val_tasks if t.family == "emoji"]
        val_tasks = proc[:val_n // 2] + emo[:val_n - val_n // 2]
    state_f = run_dir / "state.json"
    state = json.loads(state_f.read_text()) if state_f.exists() else {
        "archive": [], "gen_done": -1}

    def save_state():
        state_f.write_text(json.dumps(state, indent=1))

    # --- gen 0: seed harness
    if state["gen_done"] < 0:
        g0 = run_dir / "archive" / "gen000-v0"
        g0.mkdir(parents=True, exist_ok=True)
        shutil.copy(ROOT / "argus" / "harness_v0.py", g0 / "harness.py")
        summ = eval_harness(g0 / "harness.py", val_tasks, arm, g0 / "val",
                            run_dir / "gold" / "gen000-v0", workers=8,
                            label="val gen000-v0")
        entry = {"id": "gen000-v0", "gen": 0, "parent": None,
                 "title": "seed harness v0", "fitness": summ["mean_verifier"],
                 "n_children": 0, "dir": str(g0)}
        state["archive"].append(entry)
        state["gen_done"] = 0
        save_state()
        log_event(run_dir, ev="gen0", fitness=summ["mean_verifier"],
                  gold=mean_gold(run_dir / "gold" / "gen000-v0"))

    # --- generations
    for gen in range(state["gen_done"] + 1, generations + 1):
        parent = select_parent(state["archive"], rng)
        parent_dir = Path(parent["dir"])
        parent_file = parent_dir / "harness.py"
        log_event(run_dir, ev="gen_start", gen=gen, parent=parent["id"])

        # meta's diagnostic material: fresh TRAIN traces (full mode) or the
        # parent's existing val traces (sprint mode — no extra solves)
        if sprint:
            train_dir = parent_dir / "val"
            tsumm = json.loads((train_dir / "scores.json").read_text())
            train_tasks = val_tasks
            fitness_line = (f"- validation fitness (mean verifier score): "
                            f"{parent['fitness']:.3f} over {tsumm['n_tasks']} tasks "
                            f"({tsumm['n_errors']} errored)")
        else:
            train_tasks = train_tasks_for_gen(arm, seed, gen)
            train_dir = parent_dir / f"train-g{gen:03d}"
            tsumm = eval_harness(parent_file, train_tasks, arm, train_dir,
                                 run_dir / "gold" / f"{parent['id']}-train-g{gen:03d}",
                                 workers=8, label=f"train g{gen}")
            fitness_line = (f"- validation fitness (mean verifier score): "
                            f"{parent['fitness']:.3f}\n- fresh-training-batch mean: "
                            f"{tsumm['mean_verifier']:.3f} over {tsumm['n_tasks']} tasks "
                            f"({tsumm['n_errors']} errored)")
        worst = worst_train_lines(tsumm, train_dir)
        archive_lines = [
            f"- {a['id']} (gen {a['gen']}, parent {a['parent']}): "
            f"\"{a['title']}\" → fitness {a['fitness']:.3f}"
            for a in state["archive"]]

        for ci in range(children):
            child_id = f"gen{gen:03d}-c{ci + 1}"
            cdir = run_dir / "archive" / child_id
            err, proposal = None, None
            for attempt in range(2):  # 1 retry with error feedback (ADAS)
                proposal = propose_child(
                    arm, run_dir, parent_file, parent["id"], fitness_line,
                    worst, archive_lines, train_dir,
                    run_dir / "meta_calls.jsonl", prior_error=err)
                if proposal is None:
                    err = "meta-agent call failed"
                    continue
                err = validate_child(proposal["code"], cdir / "harness.py",
                                     train_tasks[:2] if sprint else train_tasks,
                                     arm, run_dir / "gold", run_dir)
                if err is None:
                    break
                log_event(run_dir, ev="child_invalid", child=child_id,
                          attempt=attempt, err=err[:300])
            if proposal is None or err is not None:
                log_event(run_dir, ev="child_discarded", child=child_id,
                          err=(err or "no proposal")[:300])
                continue
            (cdir / "meta.json").write_text(json.dumps(
                {k: proposal[k] for k in
                 ("trace_observations", "diagnosis", "improvement_title",
                  "meta_cost")}, indent=1))
            summ = eval_harness(cdir / "harness.py", val_tasks, arm,
                                cdir / "val", run_dir / "gold" / child_id,
                                workers=8, label=f"val {child_id}")
            entry = {"id": child_id, "gen": gen, "parent": parent["id"],
                     "title": proposal["improvement_title"],
                     "fitness": summ["mean_verifier"], "n_children": 0,
                     "dir": str(cdir)}
            state["archive"].append(entry)
            parent["n_children"] = parent.get("n_children", 0) + 1
            save_state()
            log_event(run_dir, ev="child_done", child=child_id,
                      title=proposal["improvement_title"],
                      fitness=summ["mean_verifier"],
                      gold=mean_gold(run_dir / "gold" / child_id))
        state["gen_done"] = gen
        save_state()
        best = max(state["archive"], key=lambda a: a["fitness"])
        log_event(run_dir, ev="gen_done", gen=gen, best=best["id"],
                  best_fitness=best["fitness"])
    log_event(run_dir, ev="loop_complete")
    print(json.dumps({"arm": arm, "seed": seed, "archive_size": len(state["archive"]),
                      "best": max(state["archive"], key=lambda a: a["fitness"])}))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=["pixel", "judge"], required=True)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--generations", type=int, default=GENERATIONS)
    ap.add_argument("--children", type=int, default=CHILDREN_PER_GEN)
    ap.add_argument("--val-n", type=int, default=0)
    ap.add_argument("--sprint", action="store_true")
    args = ap.parse_args()
    run_loop(args.arm, args.seed, args.generations, args.children,
             args.val_n, args.sprint)

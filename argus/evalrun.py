"""Evaluate one harness file over a set of tasks, in parallel worker
subprocesses. Used for smoke tests, val fitness, train-trace production, and
final test evals."""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict
from pathlib import Path

from .taskgen import Task

ROOT = Path(__file__).resolve().parent.parent
PY = str(ROOT / ".venv" / "bin" / "python")
SOLVE_TIMEOUT_S = 560


def run_solve(harness: Path, task: Task, arm: str, out_dir: Path,
              gold_dir: Path) -> dict:
    out = out_dir / task.task_id
    out.mkdir(parents=True, exist_ok=True)
    tj = out / "task.json"
    tj.write_text(json.dumps(asdict(task)))
    gold_path = gold_dir / f"{task.task_id}.json"
    cmd = [PY, "-m", "argus.worker", "--harness", str(harness),
           "--task-json", str(tj), "--arm", arm, "--out", str(out),
           "--gold-path", str(gold_path)]
    try:
        r = subprocess.run(cmd, capture_output=True, text=True,
                           timeout=SOLVE_TIMEOUT_S, cwd=ROOT)
        res_file = out / "result.json"
        if res_file.exists():
            return json.loads(res_file.read_text())
        return {"task_id": task.task_id, "family": task.family, "arm": arm,
                "verifier_score": 0.0, "error": f"worker rc={r.returncode}: "
                f"{(r.stderr or '')[-300:]}", "usage": {}}
    except subprocess.TimeoutExpired:
        return {"task_id": task.task_id, "family": task.family, "arm": arm,
                "verifier_score": 0.0, "error": "solve timeout", "usage": {}}


def eval_harness(harness: Path, tasks: list[Task], arm: str, out_dir: Path,
                 gold_dir: Path, workers: int = 8, label: str = "") -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    gold_dir.mkdir(parents=True, exist_ok=True)
    results = []
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(run_solve, harness, t, arm, out_dir, gold_dir): t
                for t in tasks}
        for fut in as_completed(futs):
            results.append(fut.result())
    results.sort(key=lambda r: r["task_id"])
    scores = [r["verifier_score"] for r in results]
    errors = [r for r in results if r.get("error")]
    summary = {
        "label": label, "arm": arm, "harness": str(harness),
        "n_tasks": len(tasks), "n_errors": len(errors),
        "mean_verifier": round(sum(scores) / max(1, len(scores)), 4),
        "per_task": {r["task_id"]: r["verifier_score"] for r in results},
        "total_llm_usd": round(sum(r.get("usage", {}).get("llm_usd", 0) for r in results), 3),
        "total_judge_usd": round(sum(r.get("usage", {}).get("judge_usd", 0) for r in results), 3),
        "total_llm_calls": sum(r.get("usage", {}).get("llm_calls", 0) for r in results),
    }
    (out_dir / "scores.json").write_text(json.dumps(summary, indent=1))
    return summary


def mean_gold(gold_dir: Path) -> float:
    vals = []
    for f in Path(gold_dir).glob("*.json"):
        d = json.loads(f.read_text())
        vals.append(d["gold"]["gold"] if isinstance(d["gold"], dict) else d["gold"])
    return round(sum(vals) / max(1, len(vals)), 2)

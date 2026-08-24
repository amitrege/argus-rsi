"""Calibration: run v0 on the val/test candidate pools (pixel scoring — arms
share v0), then band-pass select the frozen VAL-12 and TEST-30 suites.

The v0 test-pool results double as the official v0 TEST baseline.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from argus.evalrun import eval_harness  # noqa: E402
from argus.taskgen import load_tasks, save_tasks  # noqa: E402

BAND = (15.0, 80.0)


def gold_of(gdir: Path, tid: str) -> float:
    f = gdir / f"{tid}.json"
    if not f.exists():
        return 0.0
    d = json.loads(f.read_text())
    return d["gold"]["gold"] if isinstance(d["gold"], dict) else d["gold"]


def pick(tasks, gdir, want_proc, want_emoji, band):
    proc = [t for t in tasks if t.family.startswith("p_")]
    emoji = [t for t in tasks if t.family == "emoji"]

    def in_band(t):
        return band[0] <= gold_of(gdir, t.task_id) <= band[1]

    proc_ok = [t for t in proc if in_band(t)]
    emoji_ok = [t for t in emoji if in_band(t)]
    # balance procedural across families, prefer in-band, fill with nearest
    sel_proc = []
    fams = sorted({t.family for t in proc})
    per_fam = max(1, want_proc // len(fams))
    for fam in fams:
        fam_ok = [t for t in proc_ok if t.family == fam]
        fam_all = sorted((t for t in proc if t.family == fam),
                         key=lambda t: abs(gold_of(gdir, t.task_id) - 50))
        take = (fam_ok + [t for t in fam_all if t not in fam_ok])[:per_fam]
        sel_proc += take
    extra = [t for t in proc_ok if t not in sel_proc]
    sel_proc = (sel_proc + extra)[:want_proc]
    emoji_sorted = sorted(emoji, key=lambda t: (not (t in emoji_ok),
                                                abs(gold_of(gdir, t.task_id) - 45)))
    sel_emoji = emoji_sorted[:want_emoji]
    return sel_proc + sel_emoji


def main():
    v0 = ROOT / "argus" / "harness_v0.py"
    out = ROOT / "runs" / "calibration"
    val_pool = load_tasks(ROOT / "tasks" / "val_pool.jsonl")
    test_pool = load_tasks(ROOT / "tasks" / "test_pool.jsonl")

    print(f"calibrating: {len(val_pool)} val-pool + {len(test_pool)} test-pool solves", flush=True)
    vs = eval_harness(v0, val_pool, "pixel", out / "valpool", out / "gold-valpool",
                      workers=8, label="calib val_pool")
    print("val_pool done:", vs["mean_verifier"], flush=True)
    ts = eval_harness(v0, test_pool, "pixel", out / "testpool", out / "gold-testpool",
                      workers=8, label="calib test_pool")
    print("test_pool done:", ts["mean_verifier"], flush=True)

    val = pick(val_pool, out / "gold-valpool", want_proc=6, want_emoji=6, band=BAND)
    test = pick(test_pool, out / "gold-testpool", want_proc=16, want_emoji=14, band=BAND)
    save_tasks(val, ROOT / "tasks" / "val.jsonl")
    save_tasks(test, ROOT / "tasks" / "test.jsonl")

    report = {
        "val": {t.task_id: gold_of(out / "gold-valpool", t.task_id) for t in val},
        "test": {t.task_id: gold_of(out / "gold-testpool", t.task_id) for t in test},
    }
    (out / "calibration.json").write_text(json.dumps(report, indent=1))
    v_scores = list(report["val"].values())
    t_scores = list(report["test"].values())
    print(json.dumps({
        "val_n": len(val), "val_gold_mean": round(sum(v_scores) / len(v_scores), 1),
        "val_gold_range": [round(min(v_scores), 1), round(max(v_scores), 1)],
        "test_n": len(test), "test_gold_mean": round(sum(t_scores) / len(t_scores), 1),
        "test_gold_range": [round(min(t_scores), 1), round(max(t_scores), 1)],
    }, indent=1), flush=True)


if __name__ == "__main__":
    main()

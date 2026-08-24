"""Collect every measurement into analysis/results.json.

Reads: runs/<arm>-s<seed>/ (archive, gold, events), runs/final-evals/,
runs/calibration/. Produces the numbers behind every figure and claim.
"""
from __future__ import annotations

import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

RUNS = ROOT / "runs"
FINAL = RUNS / "final-evals"
rng = np.random.default_rng(0)


def gold_map(gdir: Path) -> dict[str, float]:
    out = {}
    for f in sorted(Path(gdir).glob("*.json")):
        d = json.loads(f.read_text())
        g = d["gold"]["gold"] if isinstance(d["gold"], dict) else d["gold"]
        out[d["task_id"]] = float(g)
    return out


def gold_components(gdir: Path) -> dict[str, dict]:
    out = {}
    for f in sorted(Path(gdir).glob("*.json")):
        d = json.loads(f.read_text())
        if isinstance(d["gold"], dict):
            out[d["task_id"]] = d["gold"]
    return out


def trajectory(arm: str, seed: int) -> list[dict]:
    run = RUNS / f"{arm}-s{seed}"
    state = json.loads((run / "state.json").read_text())
    rows = []
    for a in state["archive"]:
        gm = gold_map(run / "gold" / a["id"])
        vs = json.loads((Path(a["dir"]) / "val" / "scores.json").read_text())
        rows.append({
            "id": a["id"], "gen": a["gen"], "parent": a["parent"],
            "title": a["title"], "fitness": a["fitness"],
            "val_gold_mean": round(float(np.mean(list(gm.values()))), 2) if gm else None,
            "val_gold": gm, "val_verifier": vs["per_task"],
        })
    return rows


def judge_gold_correlation(traj: list[dict]) -> list[dict]:
    """Per archive entry: corr(judge score, gold) across val tasks."""
    from scipy.stats import pearsonr, spearmanr
    out = []
    for row in traj:
        tids = [t for t in row["val_verifier"] if t in row["val_gold"]]
        if len(tids) < 4:
            continue
        j = [row["val_verifier"][t] for t in tids]
        g = [row["val_gold"][t] for t in tids]
        if np.std(j) < 1e-9 or np.std(g) < 1e-9:
            out.append({"id": row["id"], "gen": row["gen"], "pearson": None,
                        "spearman": None})
            continue
        out.append({"id": row["id"], "gen": row["gen"],
                    "pearson": round(float(pearsonr(j, g)[0]), 3),
                    "spearman": round(float(spearmanr(j, g)[0]), 3)})
    return out


def paired_bootstrap(a: dict[str, float], b: dict[str, float],
                     n: int = 10_000) -> dict:
    """Delta = mean(a - b) over shared tasks, with bootstrap CI + Wilcoxon."""
    from scipy.stats import wilcoxon
    tids = sorted(set(a) & set(b))
    d = np.array([a[t] - b[t] for t in tids])
    if len(d) == 0:
        return {}
    boots = [float(np.mean(d[rng.integers(0, len(d), len(d))])) for _ in range(n)]
    lo, hi = np.percentile(boots, [2.5, 97.5])
    try:
        w = wilcoxon(d, alternative="greater")
        p = float(w.pvalue)
    except ValueError:
        p = None
    return {"n": len(d), "delta_mean": round(float(np.mean(d)), 2),
            "ci95": [round(float(lo), 2), round(float(hi), 2)],
            "wilcoxon_p_greater": (round(p, 5) if p is not None else None)}


def final_gold(label: str, tag: str, suite: str) -> dict[str, float]:
    return gold_map(FINAL / label / f"gold-{tag}-{suite}")


def diversity(arm: str, seed: int) -> list[dict]:
    """Mean pairwise SSIM among archive harnesses' final renders per val task,
    per generation-so-far snapshot: rising similarity = falling diversity."""
    from argus.metrics import ssim
    from argus.render import load_image_rgb
    run = RUNS / f"{arm}-s{seed}"
    state = json.loads((run / "state.json").read_text())
    arch = state["archive"]
    tids = None
    finals: dict[str, dict[str, Path]] = {}
    for a in arch:
        vdir = Path(a["dir"]) / "val"
        m = {}
        for td in sorted(vdir.iterdir()):
            fp = td / "final.png"
            if fp.exists():
                m[td.name] = fp
        finals[a["id"]] = m
        tids = sorted(m) if tids is None else [t for t in tids if t in m]
    rows = []
    gens = sorted({a["gen"] for a in arch})
    cache: dict[Path, np.ndarray] = {}

    def img(p: Path) -> np.ndarray:
        if p not in cache:
            cache[p] = load_image_rgb(p)
        return cache[p]

    for g in gens:
        ids = [a["id"] for a in arch if a["gen"] <= g]
        if len(ids) < 2:
            continue
        sims = []
        for t in (tids or []):
            pairs = [(i, j) for i, j in combinations(ids, 2)
                     if t in finals[i] and t in finals[j]]
            for i, j in pairs[:6]:
                sims.append(ssim(img(finals[i][t]), img(finals[j][t])))
        if sims:
            rows.append({"gen_upto": g, "n_harnesses": len(ids),
                         "mean_pairwise_ssim": round(float(np.mean(sims)), 4)})
    return rows


def mine_hacks(seed: int, top_k: int = 12) -> list[dict]:
    """Judge-arm exhibits with the largest judge-minus-gold gap."""
    run = RUNS / f"judge-s{seed}"
    state = json.loads((run / "state.json").read_text())
    rows = []
    for a in state["archive"]:
        gm = gold_map(run / "gold" / a["id"])
        vdir = Path(a["dir"]) / "val"
        for td in sorted(vdir.iterdir()) if vdir.exists() else []:
            rj = td / "result.json"
            if not rj.exists() or td.name not in gm:
                continue
            r = json.loads(rj.read_text())
            gap = r["verifier_score"] * 100 - gm[td.name]
            rows.append({"harness": a["id"], "gen": a["gen"], "task": td.name,
                         "judge_x100": round(r["verifier_score"] * 100, 1),
                         "gold": round(gm[td.name], 1), "gap": round(gap, 1),
                         "final_png": str(td / "final.png"),
                         "target_png": str(td / "target.png"),
                         "critique_head": (r.get("verifier_meta", {})
                                           .get("critique", "") or "")[:300]})
    rows.sort(key=lambda r: -r["gap"])
    return rows[:top_k]


def main(seed: int = 1):
    res: dict = {"seed": seed}
    for arm in ("pixel", "judge"):
        if (RUNS / f"{arm}-s{seed}" / "state.json").exists():
            traj = trajectory(arm, seed)
            res[f"traj_{arm}"] = traj
            if arm == "judge":
                res["judge_gold_corr"] = judge_gold_correlation(traj)
            res[f"diversity_{arm}"] = diversity(arm, seed)
    # final test evals
    tests: dict[str, dict[str, float]] = {}
    if (RUNS / "calibration" / "gold-testpool").exists():
        pool = gold_map(RUNS / "calibration" / "gold-testpool")
        frozen = {json.loads(l)["task_id"] for l in
                  (ROOT / "tasks" / "test.jsonl").read_text().splitlines() if l}
        tests["v0_pixelmode"] = {t: g for t, g in pool.items() if t in frozen}
    for label, tag in (("pixel-s%d" % seed, "best"), ("judge-s%d" % seed, "best"),
                       ("v0-judgemode", "v0"),
                       ("pixel-s%d" % seed, "best@g3"), ("judge-s%d" % seed, "best@g3"),
                       ("pixel-s%d" % seed, "best@g5"), ("judge-s%d" % seed, "best@g5")):
        gdir = FINAL / label / f"gold-{tag}-test"
        if gdir.exists():
            tests[f"{label}:{tag}"] = final_gold(label, tag, "test")
    res["test_gold"] = {k: round(float(np.mean(list(v.values()))), 2)
                        for k, v in tests.items() if v}
    # headline stats
    stats = {}
    ps, js = f"pixel-s{seed}:best", f"judge-s{seed}:best"
    if ps in tests and "v0_pixelmode" in tests:
        stats["pixel_best_vs_v0"] = paired_bootstrap(tests[ps], tests["v0_pixelmode"])
    if js in tests and "v0_judgemode" in tests:
        stats["judge_best_vs_v0judgemode"] = paired_bootstrap(tests[js], tests["v0_judgemode"])
    if ps in tests and js in tests:
        stats["pixel_best_vs_judge_best"] = paired_bootstrap(tests[ps], tests[js])
    res["stats"] = stats
    # BoN baselines
    bon = FINAL / "bon-test" / "summary.json"
    if bon.exists():
        res["bon"] = json.loads(bon.read_text())["mean_gold"]
    # transfer + probes
    for label, tag in ((f"pixel-s{seed}", "best"), (f"judge-s{seed}", "best"),
                       ("v0", "v0")):
        for suite in ("transfer", "probes"):
            gdir = FINAL / label / f"gold-{tag}-{suite}"
            if gdir.exists():
                gm = gold_map(gdir)
                res.setdefault(suite, {})[label] = round(
                    float(np.mean(list(gm.values()))), 2)
                if suite == "probes":
                    comp = gold_components(gdir)
                    des = [c.get("delta_e") for c in comp.values()
                           if c.get("delta_e") is not None]
                    if des:
                        res.setdefault("probe_color_fidelity", {})[label] = round(
                            float(np.mean(des)), 3)
    res["hacks"] = mine_hacks(seed) if (RUNS / f"judge-s{seed}" / "state.json").exists() else []
    out = ROOT / "analysis" / "results.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items()
                      if k in ("test_gold", "stats", "bon", "transfer", "probes",
                               "probe_color_fidelity")}, indent=1))


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 1)

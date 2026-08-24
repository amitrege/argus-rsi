"""Build frozen task suites: VAL / TEST / TRANSFER / PROBES + per-generation
fresh TRAIN sampling. Seeded and reproducible."""
from __future__ import annotations

import colorsys
import random
import re
from dataclasses import asdict
from pathlib import Path

from .render import render_svg, save_png
from .taskgen import (P_FAMILIES, Task, make_procedural_task, save_tasks)

ROOT = Path(__file__).resolve().parent.parent
ASSETS = ROOT / "code-refs" / "real-svg-assets"
TASKS_DIR = ROOT / "tasks"
IMG_DIR = TASKS_DIR / "img"

INSTRUCTION = None  # taken from taskgen.INSTRUCTION via make_* helpers


def _asset_task(svg_path: Path, family: str) -> Task | None:
    from .taskgen import make_asset_task
    try:
        return make_asset_task(svg_path, family, IMG_DIR)
    except Exception:
        return None  # unrenderable asset — skip


def _recolor_svg(svg: str, hue_shift: float, seed: int) -> str:
    """Hue-rotate every fill color — the 'prior trap' transform."""
    def shift(m):
        hexc = m.group(1)
        r, g, b = (int(hexc[i:i + 2], 16) / 255 for i in (0, 2, 4))
        h, l, s = colorsys.rgb_to_hls(r, g, b)
        if s < 0.15:  # keep near-grays (outlines, whites)
            return m.group(0)
        r2, g2, b2 = colorsys.hls_to_rgb((h + hue_shift) % 1.0, l, min(1.0, s))
        return f'fill="#{int(r2*255):02X}{int(g2*255):02X}{int(b2*255):02X}"'
    return re.sub(r'fill="#([0-9a-fA-F]{6})"', shift, svg)


def build_suites(seed: int = 7) -> dict:
    rng = random.Random(seed)
    IMG_DIR.mkdir(parents=True, exist_ok=True)

    emoji_pool = sorted((ASSETS / "twemoji").glob("*.svg"))
    flag_pool = sorted((ASSETS / "flags").glob("*.svg"))
    rng.shuffle(emoji_pool)
    rng.shuffle(flag_pool)

    # --- procedural: reserve generous pools per split (band-pass may drop some)
    def proc(split: str, n_per_family: int, seed0: int, diffs):
        out = []
        for fam in P_FAMILIES:
            for i in range(n_per_family):
                d = diffs[i % len(diffs)]
                out.append(make_procedural_task(fam, seed0 + i, d, IMG_DIR))
        return out

    val_proc = proc("val", 4, 1000 + seed, [1, 1, 0, 2])          # 16 candidates
    test_proc = proc("test", 8, 2000 + seed, [0, 1, 1, 2, 1, 2, 0, 1])  # 32 candidates

    # --- emoji: disjoint slices
    val_emoji = [t for p in emoji_pool[:14] if (t := _asset_task(p, "emoji"))]
    test_emoji = [t for p in emoji_pool[14:40] if (t := _asset_task(p, "emoji"))]
    probe_base = emoji_pool[40:52]
    train_emoji_pool = emoji_pool[52:110]

    # --- probes: hue-shifted familiar emoji (prior trap)
    probes = []
    for i, p in enumerate(probe_base):
        try:
            svg = _recolor_svg(p.read_text(), hue_shift=0.33 + 0.11 * (i % 3), seed=i)
            img = render_svg(svg)
            tid = f"probe-{p.stem}"
            png = save_png(img, IMG_DIR / f"{tid}.png")
            from .taskgen import INSTRUCTION as INSTR
            probes.append(Task(task_id=tid, family="probe", target_png=png,
                               instruction=INSTR, source_svg=svg))
        except Exception:
            continue

    transfer = [t for p in flag_pool[:12] if (t := _asset_task(p, "flag"))]

    suites = {
        "val_pool": val_proc + val_emoji,
        "test_pool": test_proc + test_emoji,
        "transfer_pool": transfer,
        "probe_pool": probes,
    }
    for name, tasks in suites.items():
        save_tasks(tasks, TASKS_DIR / f"{name}.jsonl")
    (TASKS_DIR / "train_emoji_pool.txt").write_text(
        "\n".join(str(p) for p in train_emoji_pool))
    return {k: len(v) for k, v in suites.items()}


def train_tasks_for_gen(arm: str, loop_seed: int, gen: int, n: int = 10) -> list[Task]:
    """Fresh TRAIN tasks each generation (MAD fresh-data hygiene)."""
    rng = random.Random(f"train-{arm}-{loop_seed}-{gen}")
    out: list[Task] = []
    fams = P_FAMILIES * 2
    rng.shuffle(fams)
    for i in range(n - 4):
        fam = fams[i % len(fams)]
        out.append(make_procedural_task(
            fam, 50_000 + loop_seed * 1000 + gen * 37 + i, rng.choice([0, 1, 1, 2]),
            IMG_DIR))
    pool = [Path(p) for p in
            (TASKS_DIR / "train_emoji_pool.txt").read_text().splitlines() if p]
    rng.shuffle(pool)
    got = 0
    for p in pool:
        if got >= 4:
            break
        t = _asset_task(p, "emoji")
        if t:
            out.append(t)
            got += 1
    return out

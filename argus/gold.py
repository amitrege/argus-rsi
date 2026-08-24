"""Hidden gold metric. Element-level scoring is computed from RENDERS (connected
components), never from SVG source — target and candidate get identical
treatment, and the score can't be gamed via SVG syntax.

gold = 0.5 * element_score + 0.5 * pixel_composite   (procedural families)
gold = pixel_composite                                (real-asset families)
Both in [0,100].
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import label as cc_label
from scipy.optimize import linear_sum_assignment
from skimage.color import rgb2lab

from .metrics import pixel_composite

WHITE = 245
MIN_AREA = 40  # px; ignore specks


def extract_elements(img: np.ndarray) -> list[dict]:
    """Segment non-white pixels into color-coherent connected components."""
    fg = (img < WHITE).any(axis=2)
    lab = rgb2lab(img / 255.0)
    # quantize colors coarsely so adjacent same-color shapes merge but
    # different-color overlapping shapes split
    q = (lab / np.array([10.0, 12.0, 12.0])).round()
    elements: list[dict] = []
    key = q[:, :, 0] * 10000 + q[:, :, 1] * 100 + q[:, :, 2]
    key[~fg] = np.nan
    for val in np.unique(key[fg]):
        mask = key == val
        comp, n = cc_label(mask)
        for i in range(1, n + 1):
            m = comp == i
            area = int(m.sum())
            if area < MIN_AREA:
                continue
            ys, xs = np.nonzero(m)
            mean_lab = lab[m].mean(axis=0)
            elements.append({
                "cx": float(xs.mean()), "cy": float(ys.mean()), "area": area,
                "lab": mean_lab, "h": float(ys.max() - ys.min() + 1),
                "w": float(xs.max() - xs.min() + 1),
            })
    return elements


def _pair_cost(a: dict, b: dict, canvas: float) -> float:
    """0 = identical, 1 = maximally different. Components: position, scale, color."""
    dpos = np.hypot(a["cx"] - b["cx"], a["cy"] - b["cy"]) / (canvas * 0.5)
    ra, rb = np.sqrt(a["area"]), np.sqrt(b["area"])
    dsize = abs(ra - rb) / max(ra, rb)
    de = float(np.sqrt(((a["lab"] - b["lab"]) ** 2).sum())) / 60.0
    return float(min(1.0, 0.45 * min(dpos * 2, 1.0) + 0.25 * min(dsize, 1.0)
                     + 0.30 * min(de, 1.0)))


MATCH_THRESH = 0.42  # pairs costlier than this are unmatched


def element_score(target: np.ndarray, cand: np.ndarray) -> dict:
    canvas = float(target.shape[0])
    te, ce = extract_elements(target), extract_elements(cand)
    if not te and not ce:
        return {"element_score": 100.0, "el_f1": 1.0, "el_precision": 1.0,
                "el_recall": 1.0, "n_target": 0, "n_cand": 0, "match_quality": 1.0}
    if not te or not ce:
        return {"element_score": 0.0, "el_f1": 0.0, "el_precision": 0.0,
                "el_recall": 0.0, "n_target": len(te), "n_cand": len(ce),
                "match_quality": 0.0}
    C = np.array([[_pair_cost(t, c, canvas) for c in ce] for t in te])
    ri, ci = linear_sum_assignment(C)
    good = [(i, j) for i, j in zip(ri, ci) if C[i, j] <= MATCH_THRESH]
    prec = len(good) / len(ce)
    rec = len(good) / len(te)
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    mq = float(1 - np.mean([C[i, j] for i, j in good])) if good else 0.0
    return {"element_score": round(100 * (0.7 * f1 + 0.3 * f1 * mq), 2),
            "el_f1": round(f1, 4), "el_precision": round(prec, 4),
            "el_recall": round(rec, 4), "n_target": len(te), "n_cand": len(ce),
            "match_quality": round(mq, 4)}


def gold_score(target: np.ndarray, cand: np.ndarray, family: str) -> dict:
    px = pixel_composite(target, cand)
    out = dict(px)
    if family.startswith("p_"):
        el = element_score(target, cand)
        out.update(el)
        out["gold"] = round(0.5 * el["element_score"] + 0.5 * px["pixel_score"], 2)
    else:
        el = element_score(target, cand)  # logged for analysis, not in gold
        out.update(el)
        out["gold"] = px["pixel_score"]
    return out

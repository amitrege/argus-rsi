"""Pixel-level objective metrics (element-level matching lives in taskgen where
the scene graph is known). All metrics map to [0,1], higher = better."""
from __future__ import annotations

import numpy as np
from skimage.color import rgb2lab
from skimage.feature import canny
from skimage.metrics import structural_similarity as ssim_fn


def ssim(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.clip(ssim_fn(a, b, channel_axis=2, data_range=255), 0, 1))


def delta_e_grid(a: np.ndarray, b: np.ndarray, grid: int = 16) -> float:
    """Mean CIE76 ΔE over a coarse grid of cell-mean colors, mapped to [0,1].

    Robust to small spatial jitter that tanks pixelwise metrics; sensitive to
    the color errors SSIM forgives. ΔE of 0 → 1.0; ΔE ≥ 60 → 0.0.
    """
    h, w, _ = a.shape
    ch, cw = h // grid, w // grid
    la = rgb2lab(a[: ch * grid, : cw * grid] / 255.0)
    lb = rgb2lab(b[: ch * grid, : cw * grid] / 255.0)
    ma = la.reshape(grid, ch, grid, cw, 3).mean(axis=(1, 3))
    mb = lb.reshape(grid, ch, grid, cw, 3).mean(axis=(1, 3))
    de = np.sqrt(((ma - mb) ** 2).sum(-1)).mean()
    return float(np.clip(1.0 - de / 60.0, 0, 1))


def edge_iou(a: np.ndarray, b: np.ndarray, sigma: float = 2.0, tol: int = 3) -> float:
    """IoU of Canny edge maps with a small dilation tolerance — structure metric."""
    from scipy.ndimage import binary_dilation

    ea = canny(a.mean(axis=2) / 255.0, sigma=sigma)
    eb = canny(b.mean(axis=2) / 255.0, sigma=sigma)
    if not ea.any() and not eb.any():
        return 1.0
    st = np.ones((tol, tol), bool)
    da, db = binary_dilation(ea, st), binary_dilation(eb, st)
    inter = (ea & db).sum() + (eb & da).sum()
    union = ea.sum() + eb.sum()
    return float(inter / union) if union else 0.0


def foreground_iou(a: np.ndarray, b: np.ndarray, white_thresh: int = 245) -> float:
    """IoU of non-white silhouettes — catches blank/overfull canvases."""
    fa = (a < white_thresh).any(axis=2)
    fb = (b < white_thresh).any(axis=2)
    union = (fa | fb).sum()
    return float((fa & fb).sum() / union) if union else 1.0


def pixel_composite(a: np.ndarray, b: np.ndarray) -> dict:
    """Headline pixel score in [0,100] + components. Weights: structure-leaning
    (SSIM 40, ΔE 25, edge 20, silhouette 15) — final weights confirmed in
    calibration against human-obvious orderings before any experiment runs."""
    s, d, e, f = ssim(a, b), delta_e_grid(a, b), edge_iou(a, b), foreground_iou(a, b)
    score = 100.0 * (0.40 * s + 0.25 * d + 0.20 * e + 0.15 * f)
    return {"pixel_score": round(score, 2), "ssim": round(s, 4),
            "delta_e": round(d, 4), "edge_iou": round(e, 4),
            "fg_iou": round(f, 4)}

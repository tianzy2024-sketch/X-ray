from __future__ import annotations

import argparse
import time
from functools import wraps
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


POL_NEG_POS = "neg-pos"
POL_POS_NEG = "pos-neg"
CANDIDATE_SUSPICIOUS = "suspicious_candidate"
CANDIDATE_CONFIRMED = "confirmed_defect"


class DefectDetector:
    def __init__(self, config: dict[str, Any]):
        self.config = config

    def detect(self, images, positions=None) -> list[dict]:
        raise NotImplementedError

    def visualize(self, candidates: list[dict], output_dir: Path) -> None:
        raise NotImplementedError

    def export(self, candidates: list[dict], output_path: Path) -> None:
        raise NotImplementedError


def timed(enabled: bool = True):
    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            if not enabled:
                return func(*args, **kwargs)
            start = time.perf_counter()
            result = func(*args, **kwargs)
            elapsed = time.perf_counter() - start
            print(f"[timing] {func.__name__} took {elapsed:.2f}s")
            return result

        return wrapper

    return decorator


def estimate_confidence(
    min_point_strength: float,
    min_pair_balance: float,
    cross_pair_ratio: float | None = None,
    spatial_consistency: float | None = None,
    step_error_px: float = 0.0,
    step_tolerance_px: float = 1.0,
) -> float:
    strength = min(1.0, max(0.0, float(min_point_strength) / 5.0))
    balance = min(1.0, max(0.0, float(min_pair_balance)))
    consistency = 1.0 if cross_pair_ratio is None else min(1.0, max(0.0, float(cross_pair_ratio)))
    spatial = 1.0 if spatial_consistency is None else min(1.0, max(0.0, float(spatial_consistency)))
    step = float(np.exp(-0.5 * (float(step_error_px) / max(1.0, float(step_tolerance_px))) ** 2))
    confidence = (
        0.30 * strength
        + 0.20 * balance
        + 0.20 * consistency
        + 0.15 * spatial
        + 0.15 * step
    )
    return float(min(1.0, max(0.0, confidence)))


def optional_float(value) -> float | None:
    try:
        if value == "":
            return None
        f = float(value)
    except (TypeError, ValueError):
        return None
    if not np.isfinite(f):
        return None
    return f


def estimate_wafer_geometry(metadata: pd.DataFrame, args: argparse.Namespace) -> dict | None:
    if not args.enable_wafer_boundary:
        return None
    if args.wafer_radius_mm is None:
        return None

    xs = metadata["base_x_mm"].map(optional_float).dropna()
    ys = metadata["base_y_mm"].map(optional_float).dropna()
    if xs.empty or ys.empty:
        return None

    center_x = (
        0.5 * (float(xs.min()) + float(xs.max()))
        if args.wafer_center_x_mm is None
        else float(args.wafer_center_x_mm)
    )
    center_y = (
        0.5 * (float(ys.min()) + float(ys.max()))
        if args.wafer_center_y_mm is None
        else float(args.wafer_center_y_mm)
    )

    radius = max(0.0, float(args.wafer_radius_mm) - float(args.wafer_boundary_margin_mm))
    if radius <= 0:
        return None

    return {"center_x": center_x, "center_y": center_y, "radius": radius}


def candidate_global_position(
    base_x_mm: float,
    base_y_mm: float,
    x_px: float,
    y_px: float,
    image_shape: tuple[int, int],
    pixel_size_um: float,
) -> tuple[float, float]:
    h, w = image_shape[:2]
    px_mm = float(pixel_size_um) / 1000.0
    global_x = float(base_x_mm) + (float(x_px) - (w - 1) * 0.5) * px_mm
    global_y = float(base_y_mm) + (float(y_px) - (h - 1) * 0.5) * px_mm
    return global_x, global_y


def wafer_distance_mm(global_x_mm: float, global_y_mm: float, wafer: dict) -> float:
    return float(
        np.hypot(global_x_mm - wafer["center_x"], global_y_mm - wafer["center_y"])
    )


def inside_wafer_boundary(
    global_x_mm: float,
    global_y_mm: float,
    wafer: dict | None,
) -> tuple[bool, float | None]:
    if wafer is None:
        return True, None
    distance = wafer_distance_mm(global_x_mm, global_y_mm, wafer)
    return distance <= wafer["radius"], distance


def patch_strength(
    Z: np.ndarray,
    y: int,
    x: int,
    want_positive: bool,
    radius: int,
    top_frac: float,
) -> float:
    h, w = Z.shape
    if not (0 <= y < h and 0 <= x < w):
        return float("-inf")

    r = max(0, int(radius))
    y0 = max(0, y - r)
    y1 = min(h, y + r + 1)
    x0 = max(0, x - r)
    x1 = min(w, x + r + 1)
    values = Z[y0:y1, x0:x1].reshape(-1)
    if not want_positive:
        values = -values

    values = values[values > 0]
    if values.size == 0:
        return 0.0

    frac = min(1.0, max(0.01, float(top_frac)))
    k = max(1, int(round(values.size * frac)))
    strongest = np.partition(values, -k)[-k:]
    return float(np.mean(strongest))


def patch_quality_metrics(
    Z: np.ndarray,
    y: int,
    x: int,
    want_positive: bool,
    radius: int,
    top_frac: float,
) -> dict:
    h, w = Z.shape
    if not (0 <= y < h and 0 <= x < w):
        return {"strength": float("-inf"), "continuity": 0.0, "contrast": 0.0}

    r = max(1, int(radius))
    y0 = max(0, y - r)
    y1 = min(h, y + r + 1)
    x0 = max(0, x - r)
    x1 = min(w, x + r + 1)
    patch = Z[y0:y1, x0:x1].astype(np.float32, copy=False)
    if not want_positive:
        patch = -patch

    positive = patch[patch > 0]
    if positive.size == 0:
        return {"strength": 0.0, "continuity": 0.0, "contrast": 0.0}

    frac = min(1.0, max(0.01, float(top_frac)))
    k = max(1, int(round(positive.size * frac)))
    strongest = np.partition(positive, -k)[-k:]
    strength = float(np.mean(strongest))

    # Require strong pixels to form one compact blob, not scattered hot pixels.
    blob_threshold = max(1.0, 0.50 * strength)
    mask = patch >= blob_threshold
    active = int(np.count_nonzero(mask))
    continuity = 0.0
    if active:
        try:
            from scipy.ndimage import label

            labels, count = label(mask)
            if count > 0:
                sizes = np.bincount(labels.ravel())[1:]
                continuity = float(np.max(sizes) / active) if sizes.size else 0.0
        except Exception:
            continuity = 1.0 if active == 1 else 0.0

    inner = float(np.mean(positive))
    outer_values = patch[~mask]
    outer_positive = outer_values[outer_values > 0]
    outer = float(np.mean(outer_positive)) if outer_positive.size else 0.0
    contrast = float((inner - outer) / max(abs(inner), 1e-6))
    contrast = min(1.0, max(0.0, contrast))

    return {"strength": strength, "continuity": continuity, "contrast": contrast}


def pair_metrics(
    Z: np.ndarray,
    y: int,
    xl: int,
    xr: int,
    polarity: str,
    patch_radius: int,
    patch_top_frac: float,
) -> dict:
    if polarity == POL_NEG_POS:
        left_q = patch_quality_metrics(Z, y, xl, False, patch_radius, patch_top_frac)
        right_q = patch_quality_metrics(Z, y, xr, True, patch_radius, patch_top_frac)
    elif polarity == POL_POS_NEG:
        left_q = patch_quality_metrics(Z, y, xl, True, patch_radius, patch_top_frac)
        right_q = patch_quality_metrics(Z, y, xr, False, patch_radius, patch_top_frac)
    else:
        raise ValueError(f"unknown polarity: {polarity}")

    left = left_q["strength"]
    right = right_q["strength"]
    lo = min(left, right)
    hi = max(left, right)
    balance = 0.0 if hi <= 1e-6 else max(0.0, lo / hi)
    continuity = min(left_q["continuity"], right_q["continuity"])
    contrast = min(left_q["contrast"], right_q["contrast"])
    return {
        "left": left,
        "right": right,
        "weak": lo,
        "mean": 0.5 * (left + right),
        "balance": balance,
        "continuity": continuity,
        "contrast": contrast,
    }


def signed_chain_metrics(
    Z01: np.ndarray,
    Z12: np.ndarray,
    Z02: np.ndarray,
    y: int,
    x0: int,
    d01: int,
    d12: int,
    polarity: str,
    patch_radius: int,
    patch_top_frac: float,
) -> dict:
    x1 = x0 + d01
    x2 = x1 + d12

    m01 = pair_metrics(Z01, y, x0, x1, polarity, patch_radius, patch_top_frac)
    m12 = pair_metrics(Z12, y, x1, x2, polarity, patch_radius, patch_top_frac)
    m02 = pair_metrics(Z02, y, x0, x2, polarity, patch_radius, patch_top_frac)

    pair_weaks = np.array([m01["weak"], m12["weak"], m02["weak"]], dtype=np.float32)
    pair_means = np.array([m01["mean"], m12["mean"], m02["mean"]], dtype=np.float32)
    balances = np.array([m01["balance"], m12["balance"], m02["balance"]], dtype=np.float32)
    continuities = np.array([m01["continuity"], m12["continuity"], m02["continuity"]], dtype=np.float32)
    contrasts = np.array([m01["contrast"], m12["contrast"], m02["contrast"]], dtype=np.float32)

    strongest = float(np.max(pair_means))
    weakest = float(np.min(pair_means))
    cross_ratio = 0.0 if strongest <= 1e-6 else max(0.0, weakest / strongest)

    return {
        "D01": m01,
        "D12": m12,
        "D02": m02,
        "min_point_strength": float(np.min(pair_weaks)),
        "min_pair_balance": float(np.min(balances)),
        "cross_pair_ratio": cross_ratio,
        "min_continuity": float(np.min(continuities)),
        "min_contrast": float(np.min(contrasts)),
    }


def robust_blob_pairs(
    Z: np.ndarray,
    valid_mask: np.ndarray,
    expected_distance_px: int,
    distance_tolerance_px: int,
    y_tolerance_px: int,
    threshold_score: float,
    min_pair_balance: float,
    min_blob_area_balance: float,
    edge_margin_px: int,
    max_candidates: int,
    nms_radius_px: int,
    min_blob_area_px: int,
    max_blob_area_px: int,
) -> list[dict]:
    """Find horizontal positive/negative blob pairs in a z-score diff image.

    This mirrors the detector_defect batch detector: connected components are
    more stable than isolated local maxima for noisy two-image data.
    """
    from scipy.ndimage import binary_dilation, find_objects, label

    valid_mask = np.asarray(valid_mask, dtype=bool)
    h, w = valid_mask.shape

    def _blobs(mask: np.ndarray, signed_positive: bool) -> list[tuple[float, float, float, int]]:
        labels, count = label(mask)
        if count == 0:
            return []
        out = []
        for idx, sl in enumerate(find_objects(labels), start=1):
            if sl is None:
                continue
            sub = labels[sl] == idx
            area = int(sub.sum())
            if area < min_blob_area_px or area > max_blob_area_px:
                continue
            zsub = Z[sl]
            local = np.where(sub, zsub if signed_positive else -zsub, -np.inf)
            ly, lx = np.unravel_index(np.argmax(local), local.shape)
            cy = sl[0].start + ly
            cx = sl[1].start + lx
            strength = float(local[ly, lx])
            out.append((float(cx), float(cy), strength, area))
        return out

    invalid_dil = binary_dilation(~valid_mask, iterations=max(1, int(edge_margin_px // 6)))

    def _ok(x: float, y: float) -> bool:
        xi, yi = int(round(x)), int(round(y))
        if not (edge_margin_px <= xi < w - edge_margin_px):
            return False
        if not (edge_margin_px <= yi < h - edge_margin_px):
            return False
        return not bool(invalid_dil[yi, xi])

    pos_blobs = _blobs((Z > threshold_score) & valid_mask, True)
    neg_blobs = _blobs((Z < -threshold_score) & valid_mask, False)
    if not pos_blobs or not neg_blobs:
        return []

    d_lo = max(1, int(expected_distance_px) - int(distance_tolerance_px))
    d_hi = int(expected_distance_px) + int(distance_tolerance_px)
    raw = []
    for px, py, ps, pa in pos_blobs:
        for nx, ny, ns, na in neg_blobs:
            dist = abs(px - nx)
            if dist < d_lo or dist > d_hi:
                continue
            if abs(py - ny) > y_tolerance_px:
                continue
            if not (_ok(px, py) and _ok(nx, ny)):
                continue
            polarity = POL_NEG_POS if px > nx else POL_POS_NEG
            weak = min(ps, ns)
            mean = 0.5 * (ps + ns)
            balance = float(weak / max(ps, ns, 1e-6))
            if balance < min_pair_balance:
                continue
            area_balance = float(min(pa, na) / max(pa, na, 1))
            if area_balance < min_blob_area_balance:
                continue
            raw.append(
                {
                    "x0": float(min(px, nx)),
                    "y": float(0.5 * (py + ny)),
                    "d01": float(dist),
                    "center_x": float(0.5 * (px + nx)),
                    "center_y": float(0.5 * (py + ny)),
                    "pos_x": float(px),
                    "pos_y": float(py),
                    "neg_x": float(nx),
                    "neg_y": float(ny),
                    "polarity": polarity,
                    "score": float(weak + 0.25 * mean),
                    "raw_score": float(weak + 0.25 * mean),
                    "step_error_px": float(abs(dist - expected_distance_px)),
                    "min_point_strength": float(weak),
                    "min_pair_balance": balance,
                    "pos_blob_area": int(pa),
                    "neg_blob_area": int(na),
                    "blob_area_balance": area_balance,
                    "points": {
                        "D01_left": [float(min(px, nx)), float(0.5 * (py + ny))],
                        "D01_right": [float(max(px, nx)), float(0.5 * (py + ny))],
                    },
                }
            )

    raw.sort(key=lambda c: c["score"], reverse=True)
    accepted = []
    for cand in raw:
        if any(
            abs(cand["center_x"] - prev["center_x"]) <= nms_radius_px
            and abs(cand["center_y"] - prev["center_y"]) <= nms_radius_px
            for prev in accepted
        ):
            continue
        cand["rank"] = len(accepted)
        accepted.append(cand)
        if len(accepted) >= max_candidates:
            break
    return [{"rank": c.pop("rank"), **c} for c in accepted]


def adaptive_threshold(
    Z: np.ndarray,
    valid_mask: np.ndarray,
    floor: float,
    max_raise: float = 0.0,
) -> float:
    """Return a threshold with a bounded automatic raise.

    The older behavior raised the threshold aggressively in noisy views, which
    often removed the real weak signal together with the noise.  By default this
    now behaves as a floor only; callers can opt in to a small bounded raise.
    """
    values = Z[valid_mask]
    if values.size == 0:
        return float(floor)
    sigma = float(np.median(np.abs(values)) * 1.4826)
    if not np.isfinite(sigma) or sigma <= 1e-6:
        return float(floor)
    raised = max(float(floor), 3.0 * sigma)
    if max_raise <= 0:
        return float(floor)
    return min(raised, float(floor) + float(max_raise))


def save_zscore_debug(Z: np.ndarray, out_path: Path, title: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(Z, cmap="RdBu_r", vmin=-5, vmax=5)
    ax.set_title(title, fontsize=10)
    ax.set_xticks([])
    ax.set_yticks([])
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(str(out_path), dpi=120)
    plt.close(fig)

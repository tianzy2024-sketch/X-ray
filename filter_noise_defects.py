from __future__ import annotations

import argparse
import csv
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import label, maximum_filter


RUNTIME_CACHE = Path(__file__).resolve().parent / ".runtime_cache"
RUNTIME_CACHE.mkdir(exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(RUNTIME_CACHE / "matplotlib"))
os.environ.setdefault("TEMP", str(RUNTIME_CACHE / "temp"))
os.environ.setdefault("TMP", str(RUNTIME_CACHE / "temp"))
(RUNTIME_CACHE / "matplotlib").mkdir(exist_ok=True)
(RUNTIME_CACHE / "temp").mkdir(exist_ok=True)


def configure_wafer_scanner_path() -> Path:
    project_root = Path(
        os.environ.get("WAFER_SCANNER_PROJECT_ROOT", r"D:\AAA_full_dedect(0)")
    )
    src_dir = project_root / "src"
    if str(src_dir) not in sys.path:
        sys.path.insert(0, str(src_dir))
    return project_root


PROJECT_ROOT = configure_wafer_scanner_path()

try:
    from wafer_scanner.processing.defect_finder.diff_builder import (  # noqa: E402
        build_three_diffs,
        load_image,
        save_diff_image,
        save_diff_png,
    )
    from wafer_scanner.processing.defect_finder.chain_detector import (  # noqa: E402
        detect_three_position_chains,
    )
    from wafer_scanner.processing.defect_finder.pair_detector import (  # noqa: E402
        robust_zscore,
    )
    from wafer_scanner.processing.defect_finder.review_writer import (  # noqa: E402
        save_candidate_crops,
        save_candidates_csv,
        save_review_png,
    )
except ModuleNotFoundError as exc:
    if exc.name and exc.name.startswith("wafer_scanner"):
        raise ModuleNotFoundError(
            "Cannot import wafer_scanner. Set WAFER_SCANNER_PROJECT_ROOT to the "
            "project directory that contains src\\wafer_scanner, or install that "
            f"package. Current PROJECT_ROOT is: {PROJECT_ROOT}"
        ) from exc
    raise

from common_defect_utils import (  # noqa: E402
    CANDIDATE_CONFIRMED,
    POL_NEG_POS,
    POL_POS_NEG,
    adaptive_threshold,
    candidate_global_position,
    estimate_confidence,
    estimate_wafer_geometry,
    inside_wafer_boundary,
    optional_float,
    pair_metrics,
    save_zscore_debug,
    signed_chain_metrics,
    timed,
)


def resolve_image_path(run_dir: Path, image_path: str) -> Path:
    raw = Path(str(image_path))
    if raw.is_absolute() and raw.exists():
        return raw

    text = str(image_path).replace("/", "\\")
    marker = run_dir.name + "\\"
    if marker in text:
        rel = text.split(marker, 1)[1]
        return run_dir / rel

    return run_dir / text.lstrip("\\/")


def safe_load_image(path: Path, retries: int = 1):
    attempts = max(1, int(retries))
    last_error = None
    for attempt in range(1, attempts + 1):
        try:
            return load_image(path)
        except (OSError, ValueError) as exc:
            last_error = exc
            if attempt >= attempts:
                break
            time.sleep(min(2.0, 0.25 * attempt))
    raise last_error


def normalized_chain_score(
    min_point_strength: float,
    min_pair_balance: float,
    cross_pair_ratio: float,
    step_error_px: float,
    continuity: float = 1.0,
    contrast: float = 1.0,
) -> float:
    strength_score = 1.0 / (1.0 + np.exp(-(float(min_point_strength) - 2.0)))
    step_score = 1.0 / (1.0 + max(0.0, float(step_error_px)))
    continuity_score = min(1.0, max(0.0, float(continuity)))
    contrast_score = min(1.0, max(0.0, float(contrast)))
    return float(
        0.40 * strength_score
        + 0.18 * float(min_pair_balance)
        + 0.17 * float(cross_pair_ratio)
        + 0.15 * continuity_score
        + 0.05 * contrast_score
        + 0.10 * step_score
    )


def local_component_area(
    strength: np.ndarray,
    y: int,
    x: int,
    threshold: float,
    radius: int,
) -> int:
    h, w = strength.shape
    r = max(1, int(radius))
    y0 = max(0, int(y) - r)
    y1 = min(h, int(y) + r + 1)
    x0 = max(0, int(x) - r)
    x1 = min(w, int(x) + r + 1)
    mask = strength[y0:y1, x0:x1] >= threshold
    if not mask.any():
        return 0
    labels, count = label(mask)
    cy = int(y) - y0
    cx = int(x) - x0
    if not (0 <= cy < labels.shape[0] and 0 <= cx < labels.shape[1]):
        return 0
    component = labels[cy, cx]
    if component == 0:
        return 0
    return int(np.count_nonzero(labels == component))


def morphology_ok(
    Z: np.ndarray,
    y: int,
    x: int,
    want_positive: bool,
    threshold: float,
    radius: int,
    min_area: int,
    max_area: int,
) -> bool:
    if min_area <= 0 and max_area <= 0:
        return True
    strength = Z if want_positive else -Z
    area = local_component_area(strength, y, x, threshold, radius)
    if min_area > 0 and area < min_area:
        return False
    if max_area > 0 and area > max_area:
        return False
    return True


def chain_morphology_ok(
    Z01: np.ndarray,
    Z12: np.ndarray,
    Z02: np.ndarray,
    y: int,
    x0: int,
    d01: int,
    d12: int,
    polarity: str,
    threshold: float,
    radius: int,
    min_area: int,
    max_area: int,
) -> bool:
    x1 = x0 + d01
    x2 = x1 + d12
    if polarity == POL_NEG_POS:
        checks = (
            (Z01, y, x0, False),
            (Z01, y, x1, True),
            (Z12, y, x1, False),
            (Z12, y, x2, True),
            (Z02, y, x0, False),
            (Z02, y, x2, True),
        )
    else:
        checks = (
            (Z01, y, x0, True),
            (Z01, y, x1, False),
            (Z12, y, x1, True),
            (Z12, y, x2, False),
            (Z02, y, x0, True),
            (Z02, y, x2, False),
        )
    return all(
        morphology_ok(Z, yy, xx, want_positive, threshold, radius, min_area, max_area)
        for Z, yy, xx, want_positive in checks
    )


def chain_spatial_consistency(
    y0: int,
    y1: int,
    y2: int,
    d01: int,
    d12: int,
    expected_step_px: int,
    step_tolerance_px: int,
    y_tolerance: int,
) -> float:
    y_error = max(abs(int(y1) - int(y0)), abs(int(y2) - int(y0)))
    step_error = abs(int(d01) - int(expected_step_px)) + abs(
        int(d12) - int(expected_step_px)
    )
    y_score = max(0.0, 1.0 - y_error / max(1.0, float(y_tolerance)))
    step_score = max(0.0, 1.0 - step_error / max(1.0, 2.0 * float(step_tolerance_px)))
    return float(0.5 * y_score + 0.5 * step_score)


def local_peaks(
    strength: np.ndarray,
    valid_mask: np.ndarray,
    threshold: float,
    edge_margin: int,
    max_peaks: int,
    peak_radius: int,
) -> list[tuple[int, int, float]]:
    h, w = strength.shape
    local_max = strength == maximum_filter(
        strength, size=2 * int(peak_radius) + 1, mode="nearest"
    )
    local_max &= valid_mask
    if edge_margin > 0:
        local_max[:edge_margin, :] = False
        local_max[h - edge_margin :, :] = False
        local_max[:, :edge_margin] = False
        local_max[:, w - edge_margin :] = False
    local_max &= strength >= threshold
    ys, xs = np.where(local_max)
    if ys.size == 0:
        return []
    vals = strength[ys, xs]
    order = np.argsort(vals)[::-1][:max_peaks]
    return [(int(ys[i]), int(xs[i]), float(vals[i])) for i in order]


def peaks_by_row(
    peaks: list[tuple[int, int, float]],
) -> dict[int, list[tuple[int, int, float]]]:
    rows: dict[int, list[tuple[int, int, float]]] = {}
    for peak in peaks:
        rows.setdefault(peak[0], []).append(peak)
    for row_peaks in rows.values():
        row_peaks.sort(key=lambda p: p[1])
    return rows


def nearby_row_peaks(
    rows: dict[int, list[tuple[int, int, float]]],
    y: int,
    y_tolerance: int,
) -> list[tuple[int, int, float]]:
    out = []
    for yy in range(int(y) - int(y_tolerance), int(y) + int(y_tolerance) + 1):
        out.extend(rows.get(yy, []))
    out.sort(key=lambda p: p[1])
    return out


def fast_chain_search(
    Z01: np.ndarray,
    Z12: np.ndarray,
    Z02: np.ndarray,
    valid_mask: np.ndarray,
    expected_step_px: int,
    step_tolerance_px: int,
    threshold_score: float,
    edge_margin: int,
    max_candidates: int,
    max_peaks_per_polarity: int,
    peak_radius: int,
    y_tolerance: int,
    patch_radius: int,
    patch_top_frac: float,
    min_blob_area: int,
    max_blob_area: int,
    min_spatial_consistency: float,
    min_continuity: float,
    min_contrast: float,
) -> list[dict]:
    d_lo = max(1, int(expected_step_px) - int(step_tolerance_px))
    d_hi = int(expected_step_px) + int(step_tolerance_px)

    pos01 = peaks_by_row(
        local_peaks(Z01, valid_mask, threshold_score, edge_margin, max_peaks_per_polarity, peak_radius)
    )
    neg01 = peaks_by_row(
        local_peaks(-Z01, valid_mask, threshold_score, edge_margin, max_peaks_per_polarity, peak_radius)
    )
    pos12 = peaks_by_row(
        local_peaks(Z12, valid_mask, threshold_score, edge_margin, max_peaks_per_polarity, peak_radius)
    )
    neg12 = peaks_by_row(
        local_peaks(-Z12, valid_mask, threshold_score, edge_margin, max_peaks_per_polarity, peak_radius)
    )
    pos02 = peaks_by_row(
        local_peaks(Z02, valid_mask, threshold_score, edge_margin, max_peaks_per_polarity, peak_radius)
    )
    neg02 = peaks_by_row(
        local_peaks(-Z02, valid_mask, threshold_score, edge_margin, max_peaks_per_polarity, peak_radius)
    )

    best: list[dict] = []
    for polarity, left01_rows, right01_rows, left12_rows, right12_rows, left02_rows, right02_rows in (
        (POL_NEG_POS, neg01, pos01, neg12, pos12, neg02, pos02),
        (POL_POS_NEG, pos01, neg01, pos12, neg12, pos02, neg02),
    ):
        for y0, left01_peaks in left01_rows.items():
            right01_peaks = nearby_row_peaks(right01_rows, y0, y_tolerance)
            if not right01_peaks:
                continue
            right01_xs = np.array([p[1] for p in right01_peaks], dtype=np.int32)

            for y, x0, left_strength in left01_peaks:
                start = int(np.searchsorted(right01_xs, x0 + d_lo, side="left"))
                end = int(np.searchsorted(right01_xs, x0 + d_hi, side="right"))
                for y1, x1, right_strength in right01_peaks[start:end]:
                    d01 = int(x1 - x0)
                    right12_peaks = nearby_row_peaks(right12_rows, y1, y_tolerance)
                    if not right12_peaks:
                        continue
                    right12_xs = np.array([p[1] for p in right12_peaks], dtype=np.int32)
                    s12 = int(np.searchsorted(right12_xs, x1 + d_lo, side="left"))
                    e12 = int(np.searchsorted(right12_xs, x1 + d_hi, side="right"))
                    for y2, x2, _right12_strength in right12_peaks[s12:e12]:
                        d12 = int(x2 - x1)
                        left12_matches = nearby_row_peaks(left12_rows, y1, y_tolerance)
                        if not any(abs(p[1] - x1) <= peak_radius for p in left12_matches):
                            continue
                        left02_matches = nearby_row_peaks(left02_rows, y, y_tolerance)
                        right02_matches = nearby_row_peaks(right02_rows, y2, y_tolerance)
                        if not any(abs(p[1] - x0) <= peak_radius for p in left02_matches):
                            continue
                        if not any(abs(p[1] - x2) <= peak_radius for p in right02_matches):
                            continue

                        metrics = signed_chain_metrics(
                            Z01,
                            Z12,
                            Z02,
                            y,
                            x0,
                            d01,
                            d12,
                            polarity,
                            patch_radius,
                            patch_top_frac,
                        )
                        step_error = abs(d01 - int(expected_step_px)) + abs(
                            d12 - int(expected_step_px)
                        )
                        spatial_consistency = chain_spatial_consistency(
                            y,
                            y1,
                            y2,
                            d01,
                            d12,
                            expected_step_px,
                            step_tolerance_px,
                            y_tolerance,
                        )
                        if spatial_consistency < min_spatial_consistency:
                            continue
                        if metrics["min_continuity"] < min_continuity:
                            continue
                        if metrics["min_contrast"] < min_contrast:
                            continue
                        if not chain_morphology_ok(
                            Z01,
                            Z12,
                            Z02,
                            y,
                            x0,
                            d01,
                            d12,
                            polarity,
                            threshold_score,
                            patch_radius,
                            min_blob_area,
                            max_blob_area,
                        ):
                            continue
                        best.append(
                            {
                                "x0": float(x0),
                                "y": float(y),
                                "d10": float(d01),
                                "d05": float(d12),
                                "d15": float(d01 + d12),
                                "polarity": polarity,
                                "score": normalized_chain_score(
                                    metrics["min_point_strength"],
                                    metrics["min_pair_balance"],
                                    metrics["cross_pair_ratio"],
                                    step_error,
                                    metrics["min_continuity"],
                                    metrics["min_contrast"],
                                ),
                                "raw_min_point_strength": metrics["min_point_strength"],
                                "step_error_px": float(step_error),
                                "spatial_consistency": spatial_consistency,
                                "min_continuity": metrics["min_continuity"],
                                "min_contrast": metrics["min_contrast"],
                                "confidence": estimate_confidence(
                                    metrics["min_point_strength"],
                                    metrics["min_pair_balance"],
                                    metrics["cross_pair_ratio"],
                                    spatial_consistency,
                                    step_error,
                                    step_tolerance_px,
                                ),
                                "min_point_strength": metrics["min_point_strength"],
                                "min_pair_balance": metrics["min_pair_balance"],
                                "cross_pair_ratio": metrics["cross_pair_ratio"],
                                "points": {
                                    "D01_left": [float(x0), float(y)],
                                    "D01_right": [float(x1), float(y1)],
                                    "D12_left": [float(x1), float(y1)],
                                    "D12_right": [float(x2), float(y2)],
                                    "D02_left": [float(x0), float(y)],
                                    "D02_right": [float(x2), float(y2)],
                                },
                            }
                        )
                        if max_candidates > 0 and len(best) >= max(max_candidates * 50, 500):
                            return best
    return best


def rank_spatially_distinct_candidates(
    candidates: list[dict],
    max_candidates: int,
    step_tolerance_px: int,
    y_tolerance_px: int = 6,
) -> list[dict]:
    candidates.sort(key=lambda c: c["score"], reverse=True)
    accepted = []
    unlimited = int(max_candidates) <= 0
    x_tol = max(4, int(step_tolerance_px))
    y_tol = max(4, int(y_tolerance_px))
    for cand in candidates:
        duplicate = False
        for prev in accepted:
            same_origin = (
                abs(float(cand["x0"]) - float(prev["x0"])) <= x_tol
                and abs(float(cand["y"]) - float(prev["y"])) <= y_tol
            )
            if not same_origin:
                continue
            same_polarity = cand.get("polarity") == prev.get("polarity")
            same_spacing = True
            for key in ("d10", "d05", "d15", "d01"):
                if key in cand and key in prev:
                    same_spacing = (
                        abs(float(cand[key]) - float(prev[key])) <= x_tol
                    )
                    break
            if same_polarity and same_spacing:
                duplicate = True
                break
        if duplicate:
            continue
        cand["rank"] = len(accepted)
        accepted.append(cand)
        if not unlimited and len(accepted) >= max_candidates:
            break
    return [{"rank": c.pop("rank"), **c} for c in accepted]


def add_position_if_available(
    cand: dict,
    image_shape: tuple[int, int],
    base_x_mm: float | None,
    base_y_mm: float | None,
    pixel_size_um: float | None,
    wafer: dict | None,
) -> dict | None:
    if base_x_mm is None or base_y_mm is None or pixel_size_um is None:
        return cand
    global_x_mm, global_y_mm = candidate_global_position(
        base_x_mm,
        base_y_mm,
        cand["x0"],
        cand["y"],
        image_shape,
        pixel_size_um,
    )
    wafer_distance = None
    if wafer is not None:
        inside_wafer, wafer_distance = inside_wafer_boundary(
            global_x_mm, global_y_mm, wafer
        )
        if not inside_wafer:
            return None
    cand["global_x_mm"] = global_x_mm
    cand["global_y_mm"] = global_y_mm
    cand["wafer_distance_mm"] = wafer_distance
    return cand


def build_chain_candidate(
    Z01: np.ndarray,
    Z12: np.ndarray,
    Z02: np.ndarray,
    raw: dict,
    expected_step_px: int,
    step_tolerance_px: int,
    threshold_score: float,
    min_pair_balance: float,
    min_cross_pair_ratio: float,
    patch_radius: int,
    patch_top_frac: float,
    min_blob_area: int,
    max_blob_area: int,
    min_spatial_consistency: float,
    min_continuity: float,
    min_contrast: float,
    y_tolerance: int,
) -> dict | None:
    x0 = int(round(raw["x0"]))
    y = int(round(raw["y"]))
    d01 = int(round(raw["d10"]))
    d12 = int(round(raw["d05"]))
    polarity = raw["polarity"]

    metrics = signed_chain_metrics(
        Z01,
        Z12,
        Z02,
        y,
        x0,
        d01,
        d12,
        polarity,
        patch_radius,
        patch_top_frac,
    )
    if metrics["min_point_strength"] < threshold_score:
        return None
    if metrics["min_pair_balance"] < min_pair_balance:
        return None
    if metrics["cross_pair_ratio"] < min_cross_pair_ratio:
        return None

    x1 = x0 + d01
    x2 = x1 + d12
    y1 = int(round(raw.get("y1", y)))
    y2 = int(round(raw.get("y2", y)))
    step_error = abs(d01 - int(expected_step_px)) + abs(d12 - int(expected_step_px))
    spatial_consistency = chain_spatial_consistency(
        y,
        y1,
        y2,
        d01,
        d12,
        expected_step_px,
        step_tolerance_px,
        y_tolerance,
    )
    if spatial_consistency < min_spatial_consistency:
        return None
    if metrics["min_continuity"] < min_continuity:
        return None
    if metrics["min_contrast"] < min_contrast:
        return None
    if not chain_morphology_ok(
        Z01,
        Z12,
        Z02,
        y,
        x0,
        d01,
        d12,
        polarity,
        threshold_score,
        patch_radius,
        min_blob_area,
        max_blob_area,
    ):
        return None

    cand = dict(raw)
    cand["x0"] = float(x0)
    cand["y"] = float(y)
    cand["d10"] = float(d01)
    cand["d05"] = float(d12)
    cand["d15"] = float(d01 + d12)
    cand["score"] = normalized_chain_score(
        metrics["min_point_strength"],
        metrics["min_pair_balance"],
        metrics["cross_pair_ratio"],
        step_error,
        metrics["min_continuity"],
        metrics["min_contrast"],
    )
    cand["raw_min_point_strength"] = metrics["min_point_strength"]
    cand["step_error_px"] = float(step_error)
    cand["spatial_consistency"] = spatial_consistency
    cand["min_continuity"] = metrics["min_continuity"]
    cand["min_contrast"] = metrics["min_contrast"]
    cand["confidence"] = estimate_confidence(
        metrics["min_point_strength"],
        metrics["min_pair_balance"],
        metrics["cross_pair_ratio"],
        spatial_consistency,
        step_error,
        step_tolerance_px,
    )
    cand["min_point_strength"] = metrics["min_point_strength"]
    cand["min_pair_balance"] = metrics["min_pair_balance"]
    cand["cross_pair_ratio"] = metrics["cross_pair_ratio"]
    cand["points"] = {
        "D01_left": [float(x0), float(y)],
        "D01_right": [float(x1), float(y1)],
        "D12_left": [float(x1), float(y1)],
        "D12_right": [float(x2), float(y2)],
        "D02_left": [float(x0), float(y)],
        "D02_right": [float(x2), float(y2)],
    }
    return cand


def scan_candidates_for_view(
    D01: np.ndarray,
    D12: np.ndarray,
    D02: np.ndarray,
    valid_mask: np.ndarray,
    expected_step_px: int,
    step_tolerance_px: int,
    threshold_score: float,
    min_pair_balance: float,
    min_cross_pair_ratio: float,
    edge_margin: int,
    max_candidates: int,
    smooth_sigma: float,
    bg_sigma: float,
    patch_radius: int,
    patch_top_frac: float,
    max_peaks_per_polarity: int,
    peak_radius: int,
    y_tolerance: int,
    min_blob_area: int,
    max_blob_area: int,
    min_spatial_consistency: float,
    min_continuity: float,
    min_contrast: float,
    slow_chain_detector: bool,
    use_adaptive_threshold: bool,
    base_x_mm: float | None = None,
    base_y_mm: float | None = None,
    pixel_size_um: float | None = None,
    wafer: dict | None = None,
) -> tuple[list[dict], tuple[np.ndarray, np.ndarray, np.ndarray], float]:
    Z01 = robust_zscore(D01, valid_mask, smooth_sigma=smooth_sigma, bg_sigma=bg_sigma)
    Z12 = robust_zscore(D12, valid_mask, smooth_sigma=smooth_sigma, bg_sigma=bg_sigma)
    Z02 = robust_zscore(D02, valid_mask, smooth_sigma=smooth_sigma, bg_sigma=bg_sigma)
    effective_threshold = float(threshold_score)
    if use_adaptive_threshold:
        effective_threshold = max(
            adaptive_threshold(Z01, valid_mask, threshold_score, max_raise=0.0),
            adaptive_threshold(Z12, valid_mask, threshold_score, max_raise=0.0),
            adaptive_threshold(Z02, valid_mask, threshold_score, max_raise=0.0),
        )

    candidates = []
    if slow_chain_detector:
        raw_candidates = detect_three_position_chains(
            D01,
            D12,
            D02,
            valid_mask,
            expected_d10=expected_step_px,
            expected_d05=expected_step_px,
            d10_tolerance=step_tolerance_px,
            d05_tolerance=step_tolerance_px,
            y_tolerance=y_tolerance,
            threshold_score=max(1.0, effective_threshold - 0.75),
            edge_margin=edge_margin,
            max_candidates=max(max_candidates * 5, 100),
            smooth_sigma=smooth_sigma,
            bg_sigma=bg_sigma,
        )
        for raw in raw_candidates:
            cand = build_chain_candidate(
                Z01,
                Z12,
                Z02,
                raw,
                expected_step_px,
                step_tolerance_px,
                effective_threshold,
                min_pair_balance,
                min_cross_pair_ratio,
                patch_radius,
                patch_top_frac,
                min_blob_area,
                max_blob_area,
                min_spatial_consistency,
                min_continuity,
                min_contrast,
                y_tolerance,
            )
            if cand is None:
                continue
            cand = add_position_if_available(
                cand, D01.shape, base_x_mm, base_y_mm, pixel_size_um, wafer
            )
            if cand is not None:
                candidates.append(cand)
    else:
        raw_candidates = fast_chain_search(
            Z01,
            Z12,
            Z02,
            valid_mask,
            expected_step_px,
            step_tolerance_px,
            effective_threshold,
            edge_margin,
            max_candidates,
            max_peaks_per_polarity,
            peak_radius,
            y_tolerance,
            patch_radius,
            patch_top_frac,
            min_blob_area,
            max_blob_area,
            min_spatial_consistency,
            min_continuity,
            min_contrast,
        )
        for raw in raw_candidates:
            cand = add_position_if_available(
                raw, D01.shape, base_x_mm, base_y_mm, pixel_size_um, wafer
            )
            if cand is not None:
                candidates.append(cand)

    ranked = rank_spatially_distinct_candidates(
        candidates,
        max_candidates=max_candidates,
        step_tolerance_px=step_tolerance_px,
        y_tolerance_px=6,
    )
    for cand in ranked:
        cand["threshold_score"] = effective_threshold
        cand["candidate_type"] = CANDIDATE_CONFIRMED
        cand["mode"] = "three_image_chain"
    return ranked, (Z01, Z12, Z02), effective_threshold


def write_filtered_csv(candidates: list[dict], path: Path) -> None:
    fields = [
        "candidate_type",
        "mode",
        "rank",
        "x0",
        "y",
        "d10",
        "d05",
        "d15",
        "polarity",
        "score",
        "raw_min_point_strength",
        "step_error_px",
        "spatial_consistency",
        "min_continuity",
        "min_contrast",
        "confidence",
        "threshold_score",
        "min_point_strength",
        "min_pair_balance",
        "min_continuity",
        "min_contrast",
        "cross_pair_ratio",
        "global_x_mm",
        "global_y_mm",
        "wafer_distance_mm",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for c in candidates:
            writer.writerow({k: c.get(k, "") for k in fields})


def run_view(
    args,
    run_dir: Path,
    out_dir: Path,
    view_id: int,
    group: pd.DataFrame,
    wafer: dict | None,
) -> list[dict]:
    group = group.sort_values("target_index")
    paths = [resolve_image_path(run_dir, p) for p in group["image_path"].tolist()]

    img0 = safe_load_image(paths[0], retries=args.retry_count)
    img1 = safe_load_image(paths[1], retries=args.retry_count)
    img2 = safe_load_image(paths[2], retries=args.retry_count)
    D01, D12, D02, valid_mask = build_three_diffs(
        img0, img1, img2, saturation_threshold=args.saturation_threshold
    )
    base = group.iloc[0]
    base_x_mm = optional_float(base.get("base_x_mm", ""))
    base_y_mm = optional_float(base.get("base_y_mm", ""))

    view_out = out_dir / f"view_{view_id:04d}"
    view_out.mkdir(parents=True, exist_ok=True)
    if args.save_diff_tif:
        save_diff_image(view_out / "D01.tif", D01)
        save_diff_image(view_out / "D12.tif", D12)
        save_diff_image(view_out / "D02.tif", D02)
    if args.save_intermediate:
        save_diff_png(view_out / "D01.png", D01)
        save_diff_png(view_out / "D12.png", D12)
        save_diff_png(view_out / "D02.png", D02)

    candidates, z_maps, effective_threshold = scan_candidates_for_view(
        D01,
        D12,
        D02,
        valid_mask,
        expected_step_px=args.expected_step_px,
        step_tolerance_px=args.step_tolerance_px,
        threshold_score=args.threshold_score,
        min_pair_balance=args.min_pair_balance,
        min_cross_pair_ratio=args.min_cross_pair_ratio,
        edge_margin=args.edge_margin,
        max_candidates=args.max_candidates_per_view,
        smooth_sigma=args.smooth_sigma,
        bg_sigma=args.bg_sigma,
        patch_radius=args.patch_radius,
        patch_top_frac=args.patch_top_frac,
        max_peaks_per_polarity=args.max_peaks_per_polarity,
        peak_radius=args.peak_radius,
        y_tolerance=args.y_tolerance,
        min_blob_area=args.min_blob_area,
        max_blob_area=args.max_blob_area,
        min_spatial_consistency=args.min_spatial_consistency,
        min_continuity=args.min_continuity,
        min_contrast=args.min_contrast,
        slow_chain_detector=args.slow_chain_detector,
        use_adaptive_threshold=args.adaptive_threshold,
        base_x_mm=base_x_mm,
        base_y_mm=base_y_mm,
        pixel_size_um=args.pixel_size_um,
        wafer=wafer,
    )
    if args.save_intermediate:
        np.savez_compressed(
            view_out / "intermediate.npz",
            D01=D01,
            D12=D12,
            D02=D02,
            valid_mask=valid_mask,
            threshold_score=np.array(effective_threshold, dtype=np.float32),
        )
    if args.save_zscore_debug:
        for name, Z in zip(("Z01", "Z12", "Z02"), z_maps):
            save_zscore_debug(Z, view_out / f"{name}_debug.png", f"{name} robust z-score")

    save_candidates_csv(candidates, view_out / "candidates_basic.csv")
    write_filtered_csv(candidates, view_out / "candidates_filtered.csv")
    if args.save_review:
        save_review_png(img0, img1, img2, D01, D12, D02, candidates, view_out / "review.png")
    if args.crop_count > 0:
        save_candidate_crops(
            img0,
            img1,
            img2,
            D01,
            D12,
            D02,
            candidates[: args.crop_count],
            view_out / "crops",
            crop_size=args.crop_size,
        )
    return candidates


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Filter single-diff noise by three-position chain consistency."
    )
    p.add_argument(
        "--run-dir",
        default=None,
        help="auto_capture run directory",
    )
    p.add_argument("--out", default=None, help="output directory")
    p.add_argument("--expected-step-px", type=int, default=16)
    p.add_argument("--step-tolerance-px", type=int, default=4)
    p.add_argument("--threshold-score", type=float, default=2.0)
    p.add_argument("--min-pair-balance", type=float, default=0.45)
    p.add_argument("--min-cross-pair-ratio", type=float, default=0.50)
    p.add_argument("--saturation-threshold", type=float, default=4090.0)
    p.add_argument("--edge-margin", type=int, default=30)
    p.add_argument("--max-candidates-per-view", type=int, default=0)
    p.add_argument("--smooth-sigma", type=float, default=0.8)
    p.add_argument("--bg-sigma", type=float, default=20.0)
    p.add_argument("--patch-radius", type=int, default=3)
    p.add_argument("--patch-top-frac", type=float, default=0.25)
    p.add_argument("--max-peaks-per-polarity", type=int, default=800)
    p.add_argument("--peak-radius", type=int, default=6)
    p.add_argument("--y-tolerance", type=int, default=3)
    p.add_argument("--min-blob-area", type=int, default=1)
    p.add_argument("--max-blob-area", type=int, default=80)
    p.add_argument("--min-spatial-consistency", type=float, default=0.50)
    p.add_argument("--min-continuity", type=float, default=0.35)
    p.add_argument("--min-contrast", type=float, default=0.10)
    p.add_argument(
        "--slow-exhaustive",
        dest="slow_chain_detector",
        action="store_true",
        help="use legacy exhaustive chain detector for precision comparison",
    )
    p.add_argument(
        "--slow-chain-detector",
        dest="slow_chain_detector",
        action="store_true",
        help=argparse.SUPPRESS,
    )
    p.add_argument(
        "--save-diff-tif",
        action="store_true",
        help="save float32 D01/D12/D02.tif files; disabled by default to reduce IO",
    )
    p.add_argument(
        "--save-intermediate",
        action="store_true",
        help="save D01/D12/D02 PNG previews; disabled by default to reduce IO",
    )
    p.add_argument(
        "--save-zscore-debug",
        action="store_true",
        help="save Z01/Z12/Z02 debug heatmaps for threshold tuning",
    )
    p.add_argument(
        "--adaptive-threshold",
        action="store_true",
        help="raise threshold_score from robust noise statistics when needed",
    )
    p.add_argument("--save-review", action="store_true", help="save review.png per view")
    p.add_argument("--retry-count", type=int, default=1)
    p.add_argument("--crop-count", type=int, default=0)
    p.add_argument("--crop-size", type=int, default=80)
    p.add_argument("--limit-views", type=int, default=0)
    p.add_argument(
        "--disable-wafer-boundary",
        dest="enable_wafer_boundary",
        action="store_false",
        help="disable circular wafer boundary filtering",
    )
    p.set_defaults(enable_wafer_boundary=True)
    p.add_argument(
        "--wafer-center-x-mm",
        type=float,
        default=None,
        help="wafer center X in stage coordinates; defaults to scan-grid center",
    )
    p.add_argument(
        "--wafer-center-y-mm",
        type=float,
        default=None,
        help="wafer center Y in stage coordinates; defaults to scan-grid center",
    )
    p.add_argument(
        "--wafer-radius-mm",
        type=float,
        default=None,
        help="wafer radius in mm; defaults to half of the smaller scan extent",
    )
    p.add_argument(
        "--wafer-boundary-margin-mm",
        type=float,
        default=1.0,
        help="shrink wafer boundary by this margin before filtering candidates",
    )
    p.add_argument(
        "--pixel-size-um",
        type=float,
        default=5.0,
        help="image pixel size in micrometers for converting candidate pixels to stage coordinates",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    run_dir = Path(args.run_dir) if args.run_dir else Path(__file__).resolve().parent / "auto_capture_20260625_162557"
    out_dir = Path(args.out) if args.out else run_dir / "noise_filtered_defects"
    out_dir.mkdir(parents=True, exist_ok=True)

    metadata = pd.read_csv(run_dir / "metadata.csv")
    metadata = metadata[metadata["status"] == "ok"].copy()
    wafer = estimate_wafer_geometry(metadata, args)
    if wafer is not None:
        print(
            "[wafer] boundary enabled: "
            f"center=({wafer['center_x']:.3f}, {wafer['center_y']:.3f}) mm, "
            f"radius={wafer['radius']:.3f} mm"
        )
    else:
        print("[wafer] boundary disabled or unavailable")

    all_rows = []
    complete = 0
    for view_id, group in metadata.groupby("view_id"):
        target_set = set(group["target_index"].astype(int))
        if target_set != {0, 1, 2}:
            continue
        if args.limit_views and complete >= args.limit_views:
            break

        view_id_int = int(view_id)
        print(f"[view {view_id_int:04d}] filtering noise...")
        candidates = run_view(args, run_dir, out_dir, view_id_int, group, wafer)
        complete += 1

        base = group.iloc[0]
        for c in candidates:
            all_rows.append(
                {
                    "view_id": view_id_int,
                    "candidate_type": c.get("candidate_type", CANDIDATE_CONFIRMED),
                    "mode": c.get("mode", "three_image_chain"),
                    "base_x_mm": base.get("base_x_mm", ""),
                    "base_y_mm": base.get("base_y_mm", ""),
                    "rank_in_view": c["rank"],
                    "x0_px": c["x0"],
                    "y_px": c["y"],
                    "d01_px": c["d10"],
                    "d12_px": c["d05"],
                    "d02_px": c["d15"],
                    "polarity": c["polarity"],
                    "score": c["score"],
                    "raw_min_point_strength": c.get("raw_min_point_strength", ""),
                    "step_error_px": c.get("step_error_px", ""),
                    "spatial_consistency": c.get("spatial_consistency", ""),
                    "min_continuity": c.get("min_continuity", ""),
                    "min_contrast": c.get("min_contrast", ""),
                    "confidence": c.get("confidence", ""),
                    "threshold_score": c.get("threshold_score", ""),
                    "min_point_strength": c["min_point_strength"],
                    "min_pair_balance": c["min_pair_balance"],
                    "cross_pair_ratio": c["cross_pair_ratio"],
                    "global_x_mm": c.get("global_x_mm", ""),
                    "global_y_mm": c.get("global_y_mm", ""),
                    "wafer_distance_mm": c.get("wafer_distance_mm", ""),
                }
            )

    summary = out_dir / "all_filtered_candidates.csv"
    fields = [
        "view_id",
        "candidate_type",
        "mode",
        "base_x_mm",
        "base_y_mm",
        "rank_in_view",
        "x0_px",
        "y_px",
        "d01_px",
        "d12_px",
        "d02_px",
        "polarity",
        "score",
        "raw_min_point_strength",
        "step_error_px",
        "spatial_consistency",
        "min_continuity",
        "min_contrast",
        "confidence",
        "threshold_score",
        "min_point_strength",
        "min_pair_balance",
        "cross_pair_ratio",
        "global_x_mm",
        "global_y_mm",
        "wafer_distance_mm",
    ]
    with summary.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(all_rows)

    print(f"[done] complete views: {complete}")
    print(f"[done] filtered candidates: {len(all_rows)}")
    print(f"[done] summary: {summary}")


if __name__ == "__main__":
    main()


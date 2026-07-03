from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd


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
        load_image,
        save_diff_image,
        save_diff_png,
    )
    from wafer_scanner.processing.defect_finder.pair_detector import (  # noqa: E402
        robust_zscore,
    )
except ModuleNotFoundError as exc:
    if exc.name and exc.name.startswith("wafer_scanner"):
        raise ModuleNotFoundError(
            "Cannot import wafer_scanner. Set WAFER_SCANNER_PROJECT_ROOT to the "
            "project directory that contains src\\wafer_scanner, or install that "
            f"package. Current PROJECT_ROOT is: {PROJECT_ROOT}"
        ) from exc
    raise

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from scipy.ndimage import maximum_filter  # noqa: E402

from common_defect_utils import (  # noqa: E402
    CANDIDATE_SUSPICIOUS,
    POL_NEG_POS,
    POL_POS_NEG,
    adaptive_threshold,
    candidate_global_position,
    estimate_wafer_geometry,
    inside_wafer_boundary,
    optional_float,
    pair_metrics,
    robust_blob_pairs,
)


def image_sequence_number(path: Path) -> int:
    match = re.search(r"_(\d+)_MMStack", path.name)
    if match:
        return int(match.group(1))

    numbers = re.findall(r"\d+", path.stem)
    if not numbers:
        raise ValueError(f"cannot find a numeric sequence id in filename: {path.name}")
    return int(numbers[-1])


def collect_gooddata_groups(image_dir: Path, group_size: int = 3) -> list[dict]:
    suffixes = (".tif", ".tiff")
    files = sorted(
        (p for p in image_dir.iterdir() if p.is_file() and p.name.lower().endswith(suffixes)),
        key=image_sequence_number,
    )

    if not files:
        raise FileNotFoundError(f"no tif images found in {image_dir}")
    if len(files) % group_size != 0:
        raise ValueError(
            f"image count {len(files)} is not divisible by group size {group_size}"
        )

    groups = []
    for view_id, start in enumerate(range(0, len(files), group_size)):
        group_files = files[start : start + group_size]
        groups.append(
            {
                "view_id": view_id,
                "paths": group_files,
                "source_indices": [image_sequence_number(p) for p in group_files],
            }
        )
    return groups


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


def build_pair_diff(img0, img1, saturation_threshold: float) -> tuple[np.ndarray, np.ndarray]:
    a0 = np.asarray(img0, dtype=np.float32)
    a1 = np.asarray(img1, dtype=np.float32)
    if a0.shape != a1.shape:
        raise ValueError(f"image sizes differ: {a0.shape}, {a1.shape}")

    D01 = a1 - a0
    th = float(saturation_threshold)
    valid_mask = (a0 < th) & (a1 < th)
    return D01, valid_mask


def normalized_candidate_score(candidates: list[dict]) -> None:
    if not candidates:
        return

    strengths = np.array(
        [float(c.get("min_point_strength", 0.0)) for c in candidates], dtype=np.float32
    )
    balances = np.array(
        [float(c.get("min_pair_balance", 0.0)) for c in candidates], dtype=np.float32
    )
    continuities = np.array(
        [float(c.get("min_continuity", 0.0)) for c in candidates], dtype=np.float32
    )
    contrasts = np.array(
        [float(c.get("min_contrast", 0.0)) for c in candidates], dtype=np.float32
    )
    step_errors = np.array(
        [float(c.get("step_error_px", 0.0)) for c in candidates], dtype=np.float32
    )

    def norm(values: np.ndarray) -> np.ndarray:
        lo = float(np.min(values))
        hi = float(np.max(values))
        if hi <= lo + 1e-6:
            return np.ones_like(values, dtype=np.float32)
        return (values - lo) / (hi - lo)

    strength_n = norm(strengths)
    balance_n = norm(balances)
    continuity_n = np.clip(continuities, 0.0, 1.0)
    contrast_n = np.clip(contrasts, 0.0, 1.0)
    step_n = 1.0 - norm(step_errors)
    for idx, cand in enumerate(candidates):
        cand["raw_score"] = float(cand.get("score", 0.0))
        cand["score"] = float(
            0.45 * strength_n[idx]
            + 0.20 * balance_n[idx]
            + 0.15 * continuity_n[idx]
            + 0.10 * contrast_n[idx]
            + 0.10 * step_n[idx]
        )


def pair_quality_score(
    weak: float,
    balance: float,
    distance_error_px: float,
    step_tolerance_px: int,
    continuity: float = 1.0,
    contrast: float = 1.0,
) -> float:
    sigma = max(1.0, float(step_tolerance_px) * 0.5)
    distance_weight = float(np.exp(-0.5 * (float(distance_error_px) / sigma) ** 2))
    balance_weight = min(1.0, max(0.0, float(balance)) / 0.8)
    strength_weight = min(1.0, max(0.0, float(weak)) / 6.0)
    return float(
        0.45 * strength_weight
        + 0.20 * balance_weight
        + 0.15 * min(1.0, max(0.0, float(continuity)))
        + 0.10 * min(1.0, max(0.0, float(contrast)))
        + 0.10 * distance_weight
    )


def save_zscore_debug(Z: np.ndarray, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(Z, cmap="RdBu_r", vmin=-5, vmax=5)
    ax.set_title("D01 robust z-score", fontsize=10)
    ax.set_xticks([])
    ax.set_yticks([])
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(str(out_path), dpi=120)
    plt.close(fig)


def rank_pair_candidates(
    candidates: list[dict],
    max_candidates: int,
    step_tolerance_px: int,
    y_tolerance_px: int,
) -> list[dict]:
    normalized_candidate_score(candidates)
    candidates.sort(key=lambda c: c["score"], reverse=True)
    accepted = []
    x_tol = max(4, int(step_tolerance_px))
    y_tol = max(4, int(y_tolerance_px))
    for cand in candidates:
        duplicate = False
        for prev in accepted:
            if (
                cand.get("polarity") == prev.get("polarity")
                and abs(float(cand["x0"]) - float(prev["x0"])) <= x_tol
                and abs(float(cand["y"]) - float(prev["y"])) <= y_tol
            ):
                duplicate = True
                break
        if duplicate:
            continue
        cand["rank"] = len(accepted)
        accepted.append(cand)
        if len(accepted) >= max_candidates:
            break

    return [{"rank": c.pop("rank"), **c} for c in accepted]


def load_pair_diff_cached(
    paths: list[Path],
    saturation_threshold: float,
    cache_dir: Path | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, bool]:
    if cache_dir is None:
        img0 = load_image(paths[0])
        img1 = load_image(paths[1])
        D01, valid_mask = build_pair_diff(img0, img1, saturation_threshold)
        return img0, img1, D01, valid_mask, False

    cache_dir.mkdir(parents=True, exist_ok=True)
    key = "_".join(
        [
            paths[0].stem,
            str(int(paths[0].stat().st_mtime_ns)),
            paths[1].stem,
            str(int(paths[1].stat().st_mtime_ns)),
            f"sat{float(saturation_threshold):.3f}",
        ]
    )
    cache_path = cache_dir / f"{re.sub(r'[^A-Za-z0-9_.-]+', '_', key)}.npz"
    img0 = load_image(paths[0])
    img1 = load_image(paths[1])
    if cache_path.exists():
        try:
            with np.load(cache_path) as data:
                return img0, img1, data["D01"], data["valid_mask"].astype(bool), True
        except (OSError, ValueError, KeyError):
            pass

    D01, valid_mask = build_pair_diff(img0, img1, saturation_threshold)
    np.savez_compressed(cache_path, D01=D01, valid_mask=valid_mask)
    return img0, img1, D01, valid_mask, False


def scan_pair_candidates_exhaustive(
    D01: np.ndarray,
    valid_mask: np.ndarray,
    expected_step_px: int,
    step_tolerance_px: int,
    threshold_score: float,
    min_pair_balance: float,
    edge_margin: int,
    max_candidates: int,
    smooth_sigma: float,
    bg_sigma: float,
    patch_radius: int,
    patch_top_frac: float,
    min_continuity: float,
    min_contrast: float,
    base_x_mm: float | None = None,
    base_y_mm: float | None = None,
    pixel_size_um: float | None = None,
    wafer: dict | None = None,
    Z: np.ndarray | None = None,
) -> list[dict]:
    if Z is None:
        Z = robust_zscore(D01, valid_mask, smooth_sigma=smooth_sigma, bg_sigma=bg_sigma)
    h, w = Z.shape

    best: list[dict] = []
    d_lo = max(1, int(expected_step_px) - int(step_tolerance_px))
    d_hi = int(expected_step_px) + int(step_tolerance_px)
    for d01 in range(d_lo, d_hi + 1):
        if d01 >= w:
            continue
        for polarity in (POL_NEG_POS, POL_POS_NEG):
            if polarity == POL_NEG_POS:
                left_map = -Z
                right_map = Z
            else:
                left_map = Z
                right_map = -Z

            left = left_map[:, : w - d01]
            right = right_map[:, d01:]
            valid = valid_mask[:, : w - d01] & valid_mask[:, d01:]
            valid[:edge_margin, :] = False
            valid[h - edge_margin :, :] = False
            valid[:, :edge_margin] = False
            valid[:, max(w - d01 - edge_margin, 0) :] = False

            weak = np.minimum(left, right)
            strong = np.maximum(left, right)
            balance = np.zeros_like(weak, dtype=np.float32)
            np.divide(weak, strong, out=balance, where=strong > 1e-6)
            balance = np.maximum(0.0, balance)
            score = weak + 0.25 * balance
            score = np.where(valid, score, -np.inf)

            ys, xs = np.where(score >= threshold_score)
            if ys.size == 0:
                continue
            order = np.argsort(score[ys, xs])[::-1]
            for idx in order[: max_candidates * 5]:
                y = int(ys[idx])
                x0 = int(xs[idx])
                metrics = pair_metrics(
                    Z,
                    y,
                    x0,
                    x0 + d01,
                    polarity,
                    patch_radius,
                    patch_top_frac,
                )
                if metrics["weak"] < threshold_score:
                    continue
                if metrics["balance"] < min_pair_balance:
                    continue
                if metrics["continuity"] < min_continuity:
                    continue
                if metrics["contrast"] < min_contrast:
                    continue
                global_x_mm = None
                global_y_mm = None
                wafer_distance = None
                if (
                    base_x_mm is not None
                    and base_y_mm is not None
                    and pixel_size_um is not None
                ):
                    global_x_mm, global_y_mm = candidate_global_position(
                        base_x_mm,
                        base_y_mm,
                        x0,
                        y,
                        D01.shape,
                        pixel_size_um,
                    )
                    if wafer is not None:
                        inside_wafer, wafer_distance = inside_wafer_boundary(
                            global_x_mm, global_y_mm, wafer
                        )
                        if not inside_wafer:
                            continue
                cand = {
                    "x0": float(x0),
                    "y": float(y),
                    "d01": float(d01),
                    "polarity": polarity,
                    "score": pair_quality_score(
                        metrics["weak"],
                        metrics["balance"],
                        abs(d01 - int(expected_step_px)),
                        step_tolerance_px,
                        metrics["continuity"],
                        metrics["contrast"],
                    ),
                    "step_error_px": float(abs(d01 - int(expected_step_px))),
                    "min_point_strength": metrics["weak"],
                    "min_pair_balance": metrics["balance"],
                    "min_continuity": metrics["continuity"],
                    "min_contrast": metrics["contrast"],
                    "points": {
                        "D01_left": [float(x0), float(y)],
                        "D01_right": [float(x0 + d01), float(y)],
                    },
                }
                if global_x_mm is not None and global_y_mm is not None:
                    cand["global_x_mm"] = global_x_mm
                    cand["global_y_mm"] = global_y_mm
                    cand["wafer_distance_mm"] = wafer_distance
                best.append(
                    cand
                )

    return rank_pair_candidates(
        best,
        max_candidates=max_candidates,
        step_tolerance_px=step_tolerance_px,
        y_tolerance_px=6,
    )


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


def scan_pair_candidates_fast(
    D01: np.ndarray,
    valid_mask: np.ndarray,
    expected_step_px: int,
    step_tolerance_px: int,
    threshold_score: float,
    min_pair_balance: float,
    edge_margin: int,
    max_candidates: int,
    smooth_sigma: float,
    bg_sigma: float,
    patch_radius: int,
    patch_top_frac: float,
    max_peaks_per_polarity: int,
    peak_radius: int,
    y_tolerance: int,
    min_continuity: float,
    min_contrast: float,
    base_x_mm: float | None = None,
    base_y_mm: float | None = None,
    pixel_size_um: float | None = None,
    wafer: dict | None = None,
    Z: np.ndarray | None = None,
) -> list[dict]:
    if Z is None:
        Z = robust_zscore(D01, valid_mask, smooth_sigma=smooth_sigma, bg_sigma=bg_sigma)
    d_lo = max(1, int(expected_step_px) - int(step_tolerance_px))
    d_hi = int(expected_step_px) + int(step_tolerance_px)

    positive_peaks = local_peaks(
        Z, valid_mask, threshold_score, edge_margin, max_peaks_per_polarity, peak_radius
    )
    negative_peaks = local_peaks(
        -Z, valid_mask, threshold_score, edge_margin, max_peaks_per_polarity, peak_radius
    )

    by_y_pos: dict[int, list[tuple[int, int, float]]] = {}
    by_y_neg: dict[int, list[tuple[int, int, float]]] = {}
    for peak in positive_peaks:
        by_y_pos.setdefault(peak[0], []).append(peak)
    for peak in negative_peaks:
        by_y_neg.setdefault(peak[0], []).append(peak)

    best: list[dict] = []
    for polarity, left_rows, right_rows in (
        (POL_NEG_POS, by_y_neg, by_y_pos),
        (POL_POS_NEG, by_y_pos, by_y_neg),
    ):
        for y_left, left_peaks in left_rows.items():
            nearby_rights = []
            for yy in range(y_left - y_tolerance, y_left + y_tolerance + 1):
                nearby_rights.extend(right_rows.get(yy, []))
            if not nearby_rights:
                continue

            nearby_rights.sort(key=lambda p: p[1])
            right_xs = np.array([p[1] for p in nearby_rights], dtype=np.int32)
            for y, x0, left_strength in left_peaks:
                lo = x0 + d_lo
                hi = x0 + d_hi
                start = int(np.searchsorted(right_xs, lo, side="left"))
                end = int(np.searchsorted(right_xs, hi, side="right"))
                for y_right, xr, right_strength in nearby_rights[start:end]:
                    if abs(y_right - y) > y_tolerance:
                        continue
                    d01 = int(xr - x0)
                    distance_error = abs(d01 - int(expected_step_px))
                    metrics = pair_metrics(
                        Z,
                        y,
                        x0,
                        xr,
                        polarity,
                        patch_radius,
                        patch_top_frac,
                    )
                    if metrics["weak"] < threshold_score:
                        continue
                    if min(left_strength, right_strength) < threshold_score:
                        continue
                    if metrics["balance"] < min_pair_balance:
                        continue
                    if metrics["continuity"] < min_continuity:
                        continue
                    if metrics["contrast"] < min_contrast:
                        continue
                    global_x_mm = None
                    global_y_mm = None
                    wafer_distance = None
                    if (
                        base_x_mm is not None
                        and base_y_mm is not None
                        and pixel_size_um is not None
                    ):
                        global_x_mm, global_y_mm = candidate_global_position(
                            base_x_mm,
                            base_y_mm,
                            x0,
                            y,
                            D01.shape,
                            pixel_size_um,
                        )
                        if wafer is not None:
                            inside_wafer, wafer_distance = inside_wafer_boundary(
                                global_x_mm, global_y_mm, wafer
                            )
                            if not inside_wafer:
                                continue
                    cand = {
                        "x0": float(x0),
                        "y": float(y),
                        "d01": float(d01),
                        "polarity": polarity,
                        "score": pair_quality_score(
                            metrics["weak"],
                            metrics["balance"],
                            distance_error,
                            step_tolerance_px,
                            metrics["continuity"],
                            metrics["contrast"],
                        ),
                        "step_error_px": float(distance_error),
                        "min_point_strength": metrics["weak"],
                        "min_pair_balance": metrics["balance"],
                        "min_continuity": metrics["continuity"],
                        "min_contrast": metrics["contrast"],
                        "points": {
                            "D01_left": [float(x0), float(y)],
                            "D01_right": [float(xr), float(y_right)],
                        },
                    }
                    if global_x_mm is not None and global_y_mm is not None:
                        cand["global_x_mm"] = global_x_mm
                        cand["global_y_mm"] = global_y_mm
                        cand["wafer_distance_mm"] = wafer_distance
                    best.append(
                        cand
                    )

    return rank_pair_candidates(
        best,
        max_candidates=max_candidates,
        step_tolerance_px=step_tolerance_px,
        y_tolerance_px=max(4, y_tolerance * 2),
    )


def _clim(arr, sigma=3.0):
    s = float(np.std(arr)) or 1.0
    return -sigma * s, sigma * s


def _mark(ax, x, y, color, label):
    ax.plot(
        x,
        y,
        marker="o",
        markersize=7,
        markerfacecolor="none",
        markeredgecolor=color,
        markeredgewidth=1.5,
    )
    ax.annotate(label, (x, y), color=color, fontsize=7, xytext=(3, 3), textcoords="offset points")


def save_pair_review_png(img0, img1, D01, candidates, out_path, max_show=20) -> None:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    shown = candidates[:max_show]
    if not shown:
        fig, ax = plt.subplots(figsize=(6, 2))
        ax.text(0.5, 0.5, "no candidates", ha="center", va="center")
        ax.axis("off")
        fig.savefig(str(out_path), dpi=120, bbox_inches="tight")
        plt.close(fig)
        return

    half = 70
    fig, axes = plt.subplots(len(shown), 3, figsize=(10, 3 * len(shown)))
    if len(shown) == 1:
        axes = axes.reshape(1, 3)

    for row, c in enumerate(shown):
        x0, y, d01 = c["x0"], c["y"], c["d01"]
        cx = x0 + d01 / 2.0
        panels = [("img0", img0, "img"), ("img1", img1, "img"), ("D01", D01, "diff")]
        for col, (name, arr, kind) in enumerate(panels):
            ax = axes[row, col]
            if kind == "diff":
                vmin, vmax = _clim(arr)
                ax.imshow(arr, cmap="gray", vmin=vmin, vmax=vmax)
            else:
                ax.imshow(arr, cmap="gray")
            ax.set_xlim(cx - half, cx + half)
            ax.set_ylim(y + half, y - half)
            if name == "D01":
                _mark(ax, x0, y, "red", "x0")
                _mark(ax, x0 + d01, y, "lime", "+d01")
            ax.set_title(name, fontsize=8)
            ax.set_xticks([])
            ax.set_yticks([])
            if col == 0:
                ax.set_ylabel(
                    f"#{c['rank']} x0={x0:.0f} y={y:.0f}\n"
                    f"d01={d01:.0f} score={c['score']:.2f}\n{c['polarity']}",
                    fontsize=7,
                )
    fig.suptitle(f"two-image defect review (top {len(shown)})", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    fig.savefig(str(out_path), dpi=120)
    plt.close(fig)


def save_pair_crops(img0, img1, D01, candidates, out_dir, crop_size=160) -> None:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    half = int(crop_size // 2)
    for c in candidates:
        x0, y, d01 = c["x0"], c["y"], c["d01"]
        cx = int(round(x0 + d01 / 2.0))
        cy = int(round(y))
        fig, axes = plt.subplots(1, 3, figsize=(10, 3.5))
        panels = [("img0", img0, "img"), ("img1", img1, "img"), ("D01", D01, "diff")]
        for ax, (name, arr, kind) in zip(axes, panels):
            if kind == "diff":
                vmin, vmax = _clim(arr)
                ax.imshow(arr, cmap="gray", vmin=vmin, vmax=vmax)
            else:
                ax.imshow(arr, cmap="gray")
            ax.set_xlim(cx - half, cx + half)
            ax.set_ylim(cy + half, cy - half)
            if name == "D01":
                _mark(ax, x0, y, "red", "x0")
                _mark(ax, x0 + d01, y, "lime", "+d01")
            ax.set_title(name, fontsize=8)
            ax.set_xticks([])
            ax.set_yticks([])
        fig.suptitle(
            f"#{c['rank']} x0={x0:.0f} y={y:.0f} d01={d01:.0f} "
            f"score={c['score']:.2f} {c['polarity']}",
            fontsize=9,
        )
        fig.tight_layout(rect=(0, 0, 1, 0.94))
        fig.savefig(str(out_dir / f"cand_{c['rank']:03d}.png"), dpi=110)
        plt.close(fig)


def write_filtered_csv(candidates: list[dict], path: Path) -> None:
    fields = [
        "candidate_type",
        "mode",
        "rank",
        "x0",
        "y",
        "d01",
        "polarity",
        "score",
        "raw_score",
        "step_error_px",
        "threshold_score",
        "min_score",
        "min_point_strength",
        "min_pair_balance",
        "pos_blob_area",
        "neg_blob_area",
        "blob_area_balance",
        "min_continuity",
        "min_contrast",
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
    out_dir: Path,
    view_id: int,
    paths: list[Path],
    wafer: dict | None,
    base_x_mm: float | None = None,
    base_y_mm: float | None = None,
) -> list[dict]:
    if len(paths) != 2:
        raise ValueError(f"view {view_id} must contain exactly 2 images, got {len(paths)}")

    cache_dir = out_dir / "_cache" if args.cache_diffs else None
    img0, img1, D01, valid_mask, cache_hit = load_pair_diff_cached(
        paths,
        args.saturation_threshold,
        cache_dir,
    )
    Z = None
    threshold_score = args.threshold_score
    if args.adaptive_threshold or args.save_zscore_debug:
        Z = robust_zscore(
            D01,
            valid_mask,
            smooth_sigma=args.smooth_sigma,
            bg_sigma=args.bg_sigma,
        )
        if args.adaptive_threshold:
            threshold_score = adaptive_threshold(
                Z,
                valid_mask,
                args.threshold_score,
                max_raise=args.adaptive_max_raise,
            )

    view_out = out_dir / f"view_{view_id:04d}"
    view_out.mkdir(parents=True, exist_ok=True)
    if args.save_diff_tif:
        save_diff_image(view_out / "D01.tif", D01)
    if args.save_intermediate:
        save_diff_png(view_out / "D01.png", D01)
        np.savez_compressed(
            view_out / "intermediate.npz",
            D01=D01,
            valid_mask=valid_mask,
            cache_hit=np.array(cache_hit, dtype=np.bool_),
            threshold_score=np.array(threshold_score, dtype=np.float32),
        )
    if args.save_zscore_debug and Z is not None:
        save_zscore_debug(Z, view_out / "Z01_debug.png")

    if args.detector == "blob":
        if Z is None:
            Z = robust_zscore(
                D01,
                valid_mask,
                smooth_sigma=args.smooth_sigma,
                bg_sigma=args.bg_sigma,
            )
        candidates = robust_blob_pairs(
            Z,
            valid_mask,
            expected_distance_px=args.expected_step_px,
            distance_tolerance_px=args.step_tolerance_px,
            y_tolerance_px=args.y_tolerance,
            threshold_score=threshold_score,
            min_pair_balance=args.min_pair_balance,
            min_blob_area_balance=args.min_blob_area_balance,
            edge_margin_px=args.edge_margin,
            max_candidates=args.max_candidates_per_view,
            nms_radius_px=args.nms_radius,
            min_blob_area_px=args.min_blob_area,
            max_blob_area_px=args.max_blob_area,
        )
        if base_x_mm is not None and base_y_mm is not None and args.pixel_size_um is not None:
            kept = []
            for cand in candidates:
                global_x_mm, global_y_mm = candidate_global_position(
                    base_x_mm,
                    base_y_mm,
                    cand["center_x"],
                    cand["center_y"],
                    D01.shape,
                    args.pixel_size_um,
                )
                if wafer is not None:
                    inside_wafer, wafer_distance = inside_wafer_boundary(
                        global_x_mm, global_y_mm, wafer
                    )
                    if not inside_wafer:
                        continue
                else:
                    wafer_distance = None
                cand["global_x_mm"] = global_x_mm
                cand["global_y_mm"] = global_y_mm
                cand["wafer_distance_mm"] = wafer_distance
                kept.append(cand)
            candidates = kept
    else:
        scan_fn = scan_pair_candidates_exhaustive if args.slow_exhaustive else scan_pair_candidates_fast
        scan_kwargs = {
            "D01": D01,
            "valid_mask": valid_mask,
            "expected_step_px": args.expected_step_px,
            "step_tolerance_px": args.step_tolerance_px,
            "threshold_score": threshold_score,
            "min_pair_balance": args.min_pair_balance,
            "edge_margin": args.edge_margin,
            "max_candidates": args.max_candidates_per_view,
            "smooth_sigma": args.smooth_sigma,
            "bg_sigma": args.bg_sigma,
            "patch_radius": args.patch_radius,
            "patch_top_frac": args.patch_top_frac,
            "min_continuity": args.min_continuity,
            "min_contrast": args.min_contrast,
            "base_x_mm": base_x_mm,
            "base_y_mm": base_y_mm,
            "pixel_size_um": args.pixel_size_um,
            "wafer": wafer,
        }
        if Z is not None:
            scan_kwargs["Z"] = Z
        if not args.slow_exhaustive:
            scan_kwargs.update(
                {
                    "max_peaks_per_polarity": args.max_peaks_per_polarity,
                    "peak_radius": args.peak_radius,
                    "y_tolerance": args.y_tolerance,
                }
            )
        candidates = scan_fn(**scan_kwargs)
    for cand in candidates:
        cand["threshold_score"] = threshold_score
        cand["min_score"] = args.min_score
        cand["candidate_type"] = CANDIDATE_SUSPICIOUS
        cand["mode"] = "two_image_pair"
    if args.min_score > 0:
        candidates = [c for c in candidates if float(c.get("score", 0.0)) >= args.min_score]
        for rank, cand in enumerate(candidates):
            cand["rank"] = rank

    write_filtered_csv(candidates, view_out / "candidates_filtered.csv")
    if args.save_review:
        save_pair_review_png(img0, img1, D01, candidates, view_out / "review.png")
    if args.crop_count > 0:
        save_pair_crops(
            img0,
            img1,
            D01,
            candidates[: args.crop_count],
            view_out / "crops",
            crop_size=args.crop_size,
        )
    return candidates


def apply_config_defaults(parser: argparse.ArgumentParser, config_path: str | None) -> None:
    if not config_path:
        return
    path = Path(config_path)
    with path.open("r", encoding="utf-8") as f:
        config = json.load(f)
    if not isinstance(config, dict):
        raise ValueError(f"config must be a JSON object: {path}")
    valid_dests = {
        action.dest for action in parser._actions if action.dest != argparse.SUPPRESS
    }
    unknown = sorted(set(config) - valid_dests)
    if unknown:
        raise ValueError(f"unknown config keys in {path}: {', '.join(unknown)}")
    parser.set_defaults(**config)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Filter gooddata image pairs by local peak consistency."
    )
    p.add_argument("--config", default=None, help="optional JSON config file")
    p.add_argument(
        "--image-dir",
        default=None,
        help="directory containing sequential OME-TIF images",
    )
    p.add_argument(
        "--metadata-csv",
        default=None,
        help="optional metadata with view_id/base_x_mm/base_y_mm for wafer filtering",
    )
    p.add_argument("--out", default=None, help="output directory")
    p.add_argument("--group-size", type=int, default=2)
    p.add_argument("--expected-step-px", type=int, default=16)
    p.add_argument("--step-tolerance-px", type=int, default=4)
    p.add_argument("--threshold-score", type=float, default=3.2)
    p.add_argument("--min-pair-balance", type=float, default=0.80)
    p.add_argument("--min-cross-pair-ratio", type=float, default=0.80)
    p.add_argument("--saturation-threshold", type=float, default=4000.0)
    p.add_argument("--edge-margin", type=int, default=30)
    p.add_argument("--max-candidates-per-view", type=int, default=20)
    p.add_argument("--min-score", type=float, default=5.0)
    p.add_argument("--smooth-sigma", type=float, default=0.8)
    p.add_argument("--bg-sigma", type=float, default=20.0)
    p.add_argument("--patch-radius", type=int, default=3)
    p.add_argument("--patch-top-frac", type=float, default=0.25)
    p.add_argument("--min-continuity", type=float, default=0.55)
    p.add_argument("--min-contrast", type=float, default=0.10)
    p.add_argument("--max-peaks-per-polarity", type=int, default=500)
    p.add_argument("--peak-radius", type=int, default=8)
    p.add_argument("--y-tolerance", type=int, default=3)
    p.add_argument("--detector", choices=["blob", "peak"], default="blob")
    p.add_argument("--min-blob-area", type=int, default=3)
    p.add_argument("--max-blob-area", type=int, default=300)
    p.add_argument("--min-blob-area-balance", type=float, default=0.60)
    p.add_argument("--nms-radius", type=int, default=12)
    p.add_argument(
        "--cache-diffs",
        action="store_true",
        help="cache D01 and valid_mask npz files for repeated runs",
    )
    p.add_argument(
        "--save-intermediate",
        action="store_true",
        help="save D01.png and intermediate.npz for debugging",
    )
    p.add_argument(
        "--save-zscore-debug",
        action="store_true",
        help="save Z01_debug.png heatmap for threshold tuning",
    )
    p.add_argument(
        "--adaptive-threshold",
        action="store_true",
        help="optionally raise threshold_score by a bounded amount",
    )
    p.add_argument("--adaptive-max-raise", type=float, default=0.0)
    p.add_argument(
        "--retry-count",
        type=int,
        default=1,
        help="retry each view this many times after transient read/write failures",
    )
    p.add_argument(
        "--slow-exhaustive",
        action="store_true",
        help="use the old full-image scan over every distance in the tolerance window",
    )
    p.add_argument(
        "--save-diff-tif",
        action="store_true",
        help="save float32 D01.tif files; disabled by default because it is slow and large",
    )
    p.add_argument("--save-review", action="store_true", help="save review.png for each view")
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
    p.add_argument(
        "--base-x-mm",
        type=float,
        default=None,
        help="constant base X stage coordinate used when no metadata CSV is provided",
    )
    p.add_argument(
        "--base-y-mm",
        type=float,
        default=None,
        help="constant base Y stage coordinate used when no metadata CSV is provided",
    )

    config_args, _ = p.parse_known_args()
    apply_config_defaults(p, config_args.config)
    return p.parse_args()


def run_view_with_retries(*args, retry_count: int, **kwargs) -> list[dict]:
    attempts = max(1, int(retry_count))
    last_error = None
    for attempt in range(1, attempts + 1):
        try:
            return run_view(*args, **kwargs)
        except (OSError, ValueError) as exc:
            last_error = exc
            if attempt >= attempts:
                break
            time.sleep(min(2.0, 0.25 * attempt))
            print(f"[warn] view failed on attempt {attempt}/{attempts}: {exc}; retrying")
    raise last_error


def main() -> None:
    args = parse_args()
    image_dir = Path(args.image_dir) if args.image_dir else Path(__file__).resolve().parent / "gooddata"
    out_dir = Path(args.out) if args.out else image_dir / "noise_filtered_defects"
    out_dir.mkdir(parents=True, exist_ok=True)

    groups = collect_gooddata_groups(image_dir, group_size=args.group_size)
    metadata = None
    metadata_by_view = {}
    if args.metadata_csv:
        metadata = pd.read_csv(args.metadata_csv)
        metadata_by_view = {
            int(row["view_id"]): row
            for _, row in metadata.drop_duplicates("view_id").iterrows()
        }
    wafer = estimate_wafer_geometry(metadata, args) if metadata is not None else None
    print(f"[input] image_dir: {image_dir}")
    print(f"[input] images: {len(groups) * args.group_size}, views: {len(groups)}")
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
    for group in groups:
        if args.limit_views and complete >= args.limit_views:
            break

        view_id_int = int(group["view_id"])
        paths = group["paths"]
        source_indices = group["source_indices"]
        meta_row = metadata_by_view.get(view_id_int)
        if meta_row is not None:
            base_x_mm = optional_float(meta_row.get("base_x_mm", ""))
            base_y_mm = optional_float(meta_row.get("base_y_mm", ""))
        else:
            base_x_mm = args.base_x_mm
            base_y_mm = args.base_y_mm
        print(f"[view {view_id_int:04d}] filtering noise...")
        try:
            candidates = run_view_with_retries(
                args,
                out_dir,
                view_id_int,
                paths,
                wafer,
                base_x_mm=base_x_mm,
                base_y_mm=base_y_mm,
                retry_count=args.retry_count,
            )
        except (OSError, ValueError) as exc:
            print(f"[warn] view {view_id_int:04d} skipped after retries: {exc}")
            continue
        complete += 1

        for c in candidates:
            all_rows.append(
                {
                    "view_id": view_id_int,
                    "candidate_type": c.get("candidate_type", CANDIDATE_SUSPICIOUS),
                    "mode": c.get("mode", "two_image_pair"),
                    "source_index_0": source_indices[0],
                    "source_index_1": source_indices[1],
                    "image_0": paths[0].name,
                    "image_1": paths[1].name,
                    "base_x_mm": "" if base_x_mm is None else base_x_mm,
                    "base_y_mm": "" if base_y_mm is None else base_y_mm,
                    "rank_in_view": c["rank"],
                    "x0_px": c["x0"],
                    "y_px": c["y"],
                    "d01_px": c["d01"],
                    "polarity": c["polarity"],
                    "score": c["score"],
                    "raw_score": c.get("raw_score", ""),
                    "step_error_px": c.get("step_error_px", ""),
                    "threshold_score": c.get("threshold_score", ""),
                    "min_score": args.min_score,
                    "min_point_strength": c["min_point_strength"],
                    "min_pair_balance": c["min_pair_balance"],
                    "pos_blob_area": c.get("pos_blob_area", ""),
                    "neg_blob_area": c.get("neg_blob_area", ""),
                    "blob_area_balance": c.get("blob_area_balance", ""),
                    "min_continuity": c.get("min_continuity", ""),
                    "min_contrast": c.get("min_contrast", ""),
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
        "source_index_0",
        "source_index_1",
        "image_0",
        "image_1",
        "base_x_mm",
        "base_y_mm",
        "rank_in_view",
        "x0_px",
        "y_px",
        "d01_px",
        "polarity",
        "score",
        "raw_score",
        "step_error_px",
        "threshold_score",
        "min_score",
        "min_point_strength",
        "min_pair_balance",
        "pos_blob_area",
        "neg_blob_area",
        "blob_area_balance",
        "min_continuity",
        "min_contrast",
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


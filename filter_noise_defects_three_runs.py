from __future__ import annotations

import argparse
import csv
from pathlib import Path

import pandas as pd

from common_defect_utils import CANDIDATE_CONFIRMED, estimate_wafer_geometry
from filter_noise_defects import run_view


DEFAULT_RUN_DIRS = [
    Path(r"D:\图片处理\auto_capture_20260701_165437"),
    Path(r"D:\图片处理\auto_capture_20260702_092708"),
    Path(r"D:\图片处理\auto_capture_20260702_111834"),
]


SUMMARY_FIELDS = [
    "run_name",
    "run_dir",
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


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Batch three-image chain defect filtering for selected auto_capture runs."
    )
    p.add_argument(
        "--run-dir",
        action="append",
        default=None,
        help="auto_capture run directory. Can be passed multiple times.",
    )
    p.add_argument(
        "--out-root",
        default=str(Path(__file__).resolve().parent / "three_run_noise_filtered"),
        help="root output directory for all runs",
    )
    p.add_argument("--expected-step-px", type=int, default=16)
    p.add_argument("--step-tolerance-px", type=int, default=4)
    p.add_argument("--threshold-score", type=float, default=3.2)
    p.add_argument("--min-pair-balance", type=float, default=0.70)
    p.add_argument("--min-cross-pair-ratio", type=float, default=0.80)
    p.add_argument("--saturation-threshold", type=float, default=4090.0)
    p.add_argument("--edge-margin", type=int, default=30)
    p.add_argument("--max-candidates-per-view", type=int, default=30)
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
    p.add_argument("--min-continuity", type=float, default=0.55)
    p.add_argument("--min-contrast", type=float, default=0.10)
    p.add_argument("--slow-exhaustive", dest="slow_chain_detector", action="store_true")
    p.add_argument("--save-diff-tif", action="store_true")
    p.add_argument("--save-intermediate", action="store_true")
    p.add_argument("--save-zscore-debug", action="store_true")
    p.add_argument("--adaptive-threshold", action="store_true")
    p.add_argument("--save-review", action="store_true")
    p.add_argument("--retry-count", type=int, default=1)
    p.add_argument("--crop-count", type=int, default=0)
    p.add_argument("--crop-size", type=int, default=80)
    p.add_argument("--limit-views", type=int, default=0)
    p.add_argument(
        "--disable-wafer-boundary",
        dest="enable_wafer_boundary",
        action="store_false",
    )
    p.set_defaults(enable_wafer_boundary=True)
    p.add_argument("--wafer-center-x-mm", type=float, default=None)
    p.add_argument("--wafer-center-y-mm", type=float, default=None)
    p.add_argument("--wafer-radius-mm", type=float, default=None)
    p.add_argument("--wafer-boundary-margin-mm", type=float, default=1.0)
    p.add_argument("--pixel-size-um", type=float, default=5.0)
    return p.parse_args()


def _candidate_row(run_dir: Path, view_id: int, base: pd.Series, cand: dict) -> dict:
    return {
        "run_name": run_dir.name,
        "run_dir": str(run_dir),
        "view_id": view_id,
        "candidate_type": cand.get("candidate_type", CANDIDATE_CONFIRMED),
        "mode": cand.get("mode", "three_image_chain"),
        "base_x_mm": base.get("base_x_mm", ""),
        "base_y_mm": base.get("base_y_mm", ""),
        "rank_in_view": cand["rank"],
        "x0_px": cand["x0"],
        "y_px": cand["y"],
        "d01_px": cand["d10"],
        "d12_px": cand["d05"],
        "d02_px": cand["d15"],
        "polarity": cand["polarity"],
        "score": cand["score"],
        "raw_min_point_strength": cand.get("raw_min_point_strength", ""),
        "step_error_px": cand.get("step_error_px", ""),
        "spatial_consistency": cand.get("spatial_consistency", ""),
        "min_continuity": cand.get("min_continuity", ""),
        "min_contrast": cand.get("min_contrast", ""),
        "confidence": cand.get("confidence", ""),
        "threshold_score": cand.get("threshold_score", ""),
        "min_point_strength": cand["min_point_strength"],
        "min_pair_balance": cand["min_pair_balance"],
        "cross_pair_ratio": cand["cross_pair_ratio"],
        "global_x_mm": cand.get("global_x_mm", ""),
        "global_y_mm": cand.get("global_y_mm", ""),
        "wafer_distance_mm": cand.get("wafer_distance_mm", ""),
    }


def write_summary(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=SUMMARY_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def process_run(args: argparse.Namespace, run_dir: Path, out_root: Path) -> list[dict]:
    run_dir = run_dir.resolve()
    metadata_path = run_dir / "metadata.csv"
    if not metadata_path.exists():
        raise FileNotFoundError(f"missing metadata.csv: {metadata_path}")

    run_out = out_root / run_dir.name
    run_out.mkdir(parents=True, exist_ok=True)

    metadata = pd.read_csv(metadata_path)
    metadata = metadata[metadata["status"] == "ok"].copy()
    wafer = estimate_wafer_geometry(metadata, args)
    if wafer is not None:
        print(
            f"[{run_dir.name}] wafer boundary enabled: "
            f"center=({wafer['center_x']:.3f}, {wafer['center_y']:.3f}) mm, "
            f"radius={wafer['radius']:.3f} mm"
        )
    else:
        print(f"[{run_dir.name}] wafer boundary disabled or unavailable")

    rows = []
    complete = 0
    for view_id, group in metadata.groupby("view_id"):
        target_set = set(group["target_index"].astype(int))
        if target_set != {0, 1, 2}:
            continue
        if args.limit_views and complete >= args.limit_views:
            break

        view_id_int = int(view_id)
        print(f"[{run_dir.name} view {view_id_int:04d}] filtering noise...")
        candidates = run_view(args, run_dir, run_out, view_id_int, group, wafer)
        complete += 1

        base = group.iloc[0]
        for cand in candidates:
            rows.append(_candidate_row(run_dir, view_id_int, base, cand))

    run_summary = run_out / "all_filtered_candidates.csv"
    write_summary(rows, run_summary)
    print(f"[{run_dir.name}] complete views: {complete}")
    print(f"[{run_dir.name}] filtered candidates: {len(rows)}")
    print(f"[{run_dir.name}] summary: {run_summary}")
    return rows


def main() -> None:
    args = parse_args()
    run_dirs = [Path(p) for p in args.run_dir] if args.run_dir else DEFAULT_RUN_DIRS
    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    all_rows = []
    for run_dir in run_dirs:
        all_rows.extend(process_run(args, run_dir, out_root))

    combined = out_root / "all_runs_filtered_candidates.csv"
    write_summary(all_rows, combined)
    print(f"[done] runs: {len(run_dirs)}")
    print(f"[done] all candidates: {len(all_rows)}")
    print(f"[done] combined summary: {combined}")


if __name__ == "__main__":
    main()

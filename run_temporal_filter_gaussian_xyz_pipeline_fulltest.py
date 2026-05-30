#!/usr/bin/env python3
"""
End-to-end XYZ pipeline:
1) Run temporal filtering + Gaussian smoothing on vision poses from video.
2) Convert to world frame and compare against OptiTrack.
3) Estimate XYZ bias correction.
4) Apply Gaussian filter to bias-corrected XYZ.
5) Create final comparison plot (corrected vs gaussian vs OptiTrack).
6) Save a markdown report with exact files/commands used.
"""

import argparse
import subprocess
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.gridspec import GridSpec


def run_command(cmd, cwd):
    print("\n" + "=" * 90)
    print("RUN:", " ".join(cmd))
    print("=" * 90)
    result = subprocess.run(cmd, cwd=cwd, text=True, capture_output=True)
    print(result.stdout)
    if result.returncode != 0:
        print(result.stderr)
        raise RuntimeError(f"Command failed ({result.returncode}): {' '.join(cmd)}")
    return {
        "cmd": " ".join(cmd),
        "returncode": result.returncode,
    }


def compute_metrics(pred, truth):
    valid = ~(np.isnan(pred) | np.isnan(truth))
    if not np.any(valid):
        return np.nan, np.nan, np.nan, np.nan
    err = pred[valid] - truth[valid]
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    mean = float(np.mean(err))
    std = float(np.std(err))
    return mae, rmse, mean, std


def wrap_angle_deg(data):
    """Wrap angles to [-180, 180) range."""
    return ((data + 180.0) % 360.0) - 180.0


def compute_angle_metrics(pred, truth):
    """Compute MAE, RMSE, STD for angles, handling wrap-around."""
    valid = ~(np.isnan(pred) | np.isnan(truth))
    if not np.any(valid):
        return np.nan, np.nan, np.nan, np.nan
    err = wrap_angle_deg(pred[valid] - truth[valid])
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    mean = float(np.mean(err))
    std = float(np.std(err))
    return mae, rmse, mean, std


def add_metric_box(ax, rmse, mean_abs_error, std, unit):
    stats_text = f"RMSE {rmse:.2f}{unit}\nMean {mean_abs_error:.2f}{unit}\nStd  {std:.2f}{unit}"
    ax.text(
        0.02,
        0.04,
        stats_text,
        transform=ax.transAxes,
        fontsize=7.5,
        verticalalignment='bottom',
        horizontalalignment='left',
        bbox=dict(boxstyle='round', facecolor='white', alpha=0.75),
        family='monospace',
    )


def create_gaussian_xyz_plot(filtered_csv_path, output_plot_path):
    df = pd.read_csv(filtered_csv_path)
    time = df["time"].to_numpy(dtype=float)

    # Check if rotation data exists
    has_rotation = all(c in df.columns for c in ['vision_roll_corrected', 'vision_roll_filtered', 'optitrack_roll'])
    
    if has_rotation:
        # 6 DOF: X, Y, Z position + Roll, Pitch, Yaw rotation
        axes = [
            ("X", df["vision_x_corrected"].to_numpy(dtype=float), df["vision_x_filtered"].to_numpy(dtype=float), df["optitrack_x"].to_numpy(dtype=float), "mm", False),
            ("Y", df["vision_y_corrected"].to_numpy(dtype=float), df["vision_y_filtered"].to_numpy(dtype=float), df["optitrack_y"].to_numpy(dtype=float), "mm", False),
            ("Z", df["vision_z_corrected"].to_numpy(dtype=float), df["vision_z_filtered"].to_numpy(dtype=float), df["optitrack_z"].to_numpy(dtype=float), "mm", False),
            ("Roll", df["vision_roll_corrected"].to_numpy(dtype=float), df["vision_roll_filtered"].to_numpy(dtype=float), df["optitrack_roll"].to_numpy(dtype=float), "deg", True),
            ("Pitch", df["vision_pitch_corrected"].to_numpy(dtype=float), df["vision_pitch_filtered"].to_numpy(dtype=float), df["optitrack_pitch"].to_numpy(dtype=float), "deg", True),
            ("Yaw", df["vision_yaw_corrected"].to_numpy(dtype=float), df["vision_yaw_filtered"].to_numpy(dtype=float), df["optitrack_yaw"].to_numpy(dtype=float), "deg", True),
        ]
        n_rows = 6
    else:
        # XYZ only
        axes = [
            ("X", df["vision_x_corrected"].to_numpy(dtype=float), df["vision_x_filtered"].to_numpy(dtype=float), df["optitrack_x"].to_numpy(dtype=float), "mm", False),
            ("Y", df["vision_y_corrected"].to_numpy(dtype=float), df["vision_y_filtered"].to_numpy(dtype=float), df["optitrack_y"].to_numpy(dtype=float), "mm", False),
            ("Z", df["vision_z_corrected"].to_numpy(dtype=float), df["vision_z_filtered"].to_numpy(dtype=float), df["optitrack_z"].to_numpy(dtype=float), "mm", False),
        ]
        n_rows = 3

    fig = plt.figure(figsize=(18, 6 + n_rows * 2))
    gs = GridSpec(n_rows, 2, figure=fig, hspace=0.35, wspace=0.25)

    summary = []

    for row_idx, (axis_name, corrected, gauss, truth, unit, is_angle) in enumerate(axes):
        # Apply angle wrapping if needed
        if is_angle:
            corrected = wrap_angle_deg(corrected)
            gauss = wrap_angle_deg(gauss)
            truth = wrap_angle_deg(truth)
        
        valid_all = ~(np.isnan(time) | np.isnan(corrected) | np.isnan(gauss) | np.isnan(truth))
        valid_truth = ~(np.isnan(time) | np.isnan(truth))
        valid_corrected = ~(np.isnan(time) | np.isnan(corrected))
        valid_gauss = ~(np.isnan(time) | np.isnan(gauss))

        t = time[valid_all]
        c = corrected[valid_all]
        g = gauss[valid_all]
        tr = truth[valid_all]

        if is_angle:
            err_before = wrap_angle_deg(c - tr)
            err_after = wrap_angle_deg(g - tr)
            mae_b, rmse_b, mean_b, std_b = compute_angle_metrics(c, tr)
            mae_a, rmse_a, mean_a, std_a = compute_angle_metrics(g, tr)
        else:
            err_before = c - tr
            err_after = g - tr
            mae_b, rmse_b, mean_b, std_b = compute_metrics(c, tr)
            mae_a, rmse_a, mean_a, std_a = compute_metrics(g, tr)

        summary.append({
            "axis": axis_name,
            "mae_before": mae_b,
            "mae_after": mae_a,
            "rmse_before": rmse_b,
            "rmse_after": rmse_a,
            "mean_before": mean_b,
            "mean_after": mean_a,
            "std_before": std_b,
            "std_after": std_a,
            "improvement_mae_pct": 100.0 * (mae_b - mae_a) / mae_b if mae_b > 0 else np.nan,
        })

        ax_left = fig.add_subplot(gs[row_idx, 0])
        ax_left.plot(time[valid_truth], truth[valid_truth], color="red", linewidth=1.6, alpha=0.8, label="OptiTrack")
        ax_left.plot(time[valid_corrected], corrected[valid_corrected], color="dodgerblue", linewidth=1.0, alpha=0.6, label="Vision corrected")
        ax_left.plot(time[valid_gauss], gauss[valid_gauss], color="green", linewidth=1.4, alpha=0.85, label="Gaussian filtered")
        ax_left.set_xlabel("Time (s)")
        ax_left.set_title(f"{axis_name} Comparison")
        ax_left.set_ylabel(f"{axis_name} ({unit})")
        ax_left.grid(True, alpha=0.3)
        ax_left.legend(loc="best", fontsize=8)
        add_metric_box(ax_left, rmse_a, mae_a, std_a, unit)

        ax_right = fig.add_subplot(gs[row_idx, 1])
        ax_right.plot(t, err_before, color="dodgerblue", linewidth=1.0, alpha=0.6, label="Before Gaussian")
        ax_right.plot(t, err_after, color="green", linewidth=1.2, alpha=0.85, label="After Gaussian")
        ax_right.axhline(0.0, color="black", linestyle="--", linewidth=0.8, alpha=0.5)
        ax_right.set_xlabel("Time (s)")
        ax_right.set_title(f"{axis_name} Error vs OptiTrack")
        ax_right.set_ylabel(f"Error ({unit})")
        ax_right.grid(True, alpha=0.3)
        ax_right.legend(loc="best", fontsize=8)
        add_metric_box(ax_right, rmse_a, mae_a, std_a, unit)
        ax_right.text(
            0.98,
            0.02,
            (
                f"Before: MAE={mae_b:.1f} RMSE={rmse_b:.1f} Mean={mae_b:.1f} Std={std_b:.1f}\n"
                f"After:  MAE={mae_a:.1f} RMSE={rmse_a:.1f} Mean={mae_a:.1f} Std={std_a:.1f}"
            ),
            transform=ax_right.transAxes,
            ha="right",
            va="bottom",
            fontsize=8,
            bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.35),
            family="monospace",
        )

    title = "Gaussian Filter Comparison (XYZ + RPY)" if has_rotation else "Gaussian Filter Comparison (XYZ)"
    fig.suptitle(title, fontsize=15, fontweight="bold", y=0.995)
    plt.tight_layout(rect=[0, 0, 1, 0.98])
    fig.savefig(output_plot_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    return summary


def write_report(report_path, run_name, video_path, optitrack_csv, output_dir, commands, files_used, metrics, biases):
    lines = []
    lines.append(f"# Temporal Filter Gaussian XYZ Pipeline Report\n")
    lines.append(f"Run name: {run_name}  ")
    lines.append(f"Timestamp: {datetime.now().isoformat(timespec='seconds')}\n")

    lines.append("## Inputs")
    lines.append(f"- Video: {video_path}")
    lines.append(f"- OptiTrack CSV: {optitrack_csv}\n")

    lines.append("## Commands Executed")
    for idx, item in enumerate(commands, start=1):
        lines.append(f"{idx}. {item['cmd']}")
    lines.append("")

    lines.append("## Files Used")
    for p in files_used:
        lines.append(f"- {p}")
    lines.append("")

    lines.append("## Output Files")
    for p in sorted(output_dir.glob("*")):
        lines.append(f"- {p}")
    lines.append("")

    lines.append("## Final Gaussian Comparison Metrics")
    lines.append("- Units: mm")
    for m in metrics:
        lines.append(
            f"- {m['axis']} axis: "
            f"MAE {m['mae_before']:.2f} -> {m['mae_after']:.2f}, "
            f"RMSE {m['rmse_before']:.2f} -> {m['rmse_after']:.2f}, "
            f"Mean {m['mean_before']:.2f} -> {m['mean_after']:.2f}, "
            f"STD {m['std_before']:.2f} -> {m['std_after']:.2f}, "
            f"MAE improvement {m['improvement_mae_pct']:.1f}%"
        )
    lines.append("")

    lines.append("## Estimated XYZ Bias Offsets")
    lines.append("- Definition: offset = mean(OptiTrack - Vision world)")
    lines.append(f"- X offset: {biases['x']:.3f} mm")
    lines.append(f"- Y offset: {biases['y']:.3f} mm")
    lines.append(f"- Z offset: {biases['z']:.3f} mm")
    lines.append("")

    report_path.write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description="Run temporal + gaussian XYZ pipeline for fullTest dataset and save all outputs")
    parser.add_argument("video", type=str, help="Input video path")
    parser.add_argument("--fold-type", choices=["3fold", "4fold", "5fold"], default="3fold", help="Marker fold type for constellation detection")
    parser.add_argument("--optitrack-csv", type=str, required=True, help="OptiTrack CSV path")
    parser.add_argument("--output-root", type=str, default="temporalfilter/testfull", help="Root output folder")
    parser.add_argument("--run-name", type=str, default="temporal_filter_gaussian_xyz", help="Run folder name")
    parser.add_argument("--threshold", type=float, default=600.0, help="Temporal filter threshold in mm")
    parser.add_argument("--sigma-x", type=float, default=1.5, help="Gaussian sigma for X")
    parser.add_argument("--sigma-y", type=float, default=2.0, help="Gaussian sigma for Y")
    parser.add_argument("--sigma-z", type=float, default=2.0, help="Gaussian sigma for Z")
    parser.add_argument("--max-frames", type=int, default=None, help="Optional frame limit for a quick test run")
    parser.add_argument("--det-kernel-size", type=int, default=None, help="Detector kernel size override")
    parser.add_argument("--det-min-distance", type=int, default=None, help="Detector min peak distance override")
    parser.add_argument("--det-threshold-relative", type=float, default=None, help="Detector relative threshold override")
    parser.add_argument("--det-threshold-absolute", type=float, default=None, help="Detector absolute threshold override")
    parser.add_argument("--det-phase-tolerance", type=float, default=None, help="Detector phase tolerance override in degrees")
    parser.add_argument("--det-position-tolerance-mm", type=float, default=None, help="Detector position tolerance override in mm")
    parser.add_argument("--det-min-confidence", type=float, default=None, help="Detector min confidence override")
    args = parser.parse_args()

    repo_root = Path(__file__).parent
    output_dir = (repo_root / args.output_root / args.run_name).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    video_path = Path(args.video).resolve()
    optitrack_csv = Path(args.optitrack_csv).resolve()

    poses_csv = output_dir / "poses_filtered.csv"
    annotated_video = output_dir / "annotated_filtered.mp4"
    world_plot = output_dir / "world_frame_comparison.png"
    world_csv = output_dir / "world_frame_comparison.csv"
    xyz_bias_plot = output_dir / "xyz_bias_analysis.png"
    xyz_bias_corrected_csv = output_dir / "xyz_bias_analysis_corrected.csv"
    xyz_bias_filtered_csv = output_dir / "xyz_bias_filtered.csv"
    gaussian_plot = output_dir / "gaussian_filtered_xyz_comparison.png"
    report_md = output_dir / "temporal_filter_gaussian_pipeline_report.md"

    commands = []

    cmd1 = [
        "python3", "run_temporal_filtered_pipeline.py", str(video_path),
        "--fold-type", str(args.fold_type),
        "--output-csv", str(poses_csv),
        "--output-video", str(annotated_video),
        "--threshold", str(args.threshold),
        "--gaussian-sigma-x", str(args.sigma_x),
        "--gaussian-sigma-y", str(args.sigma_y),
        "--gaussian-sigma-z", str(args.sigma_z),
    ]
    if args.max_frames is not None:
        cmd1.extend(["--max-frames", str(args.max_frames)])
    if args.det_kernel_size is not None:
        cmd1.extend(["--det-kernel-size", str(args.det_kernel_size)])
    if args.det_min_distance is not None:
        cmd1.extend(["--det-min-distance", str(args.det_min_distance)])
    if args.det_threshold_relative is not None:
        cmd1.extend(["--det-threshold-relative", str(args.det_threshold_relative)])
    if args.det_threshold_absolute is not None:
        cmd1.extend(["--det-threshold-absolute", str(args.det_threshold_absolute)])
    if args.det_phase_tolerance is not None:
        cmd1.extend(["--det-phase-tolerance", str(args.det_phase_tolerance)])
    if args.det_position_tolerance_mm is not None:
        cmd1.extend(["--det-position-tolerance-mm", str(args.det_position_tolerance_mm)])
    if args.det_min_confidence is not None:
        cmd1.extend(["--det-min-confidence", str(args.det_min_confidence)])
    commands.append(run_command(cmd1, repo_root))

    cmd2 = [
        "python3", "compare_vision_to_world_frame_fulltest.py",
        "--poses-csv", str(poses_csv),
        "--optitrack-csv", str(optitrack_csv),
        "--output-dir", str(output_dir),
        "--plot", str(world_plot),
    ]
    commands.append(run_command(cmd2, repo_root))

    cmd3 = [
        "python3", "compare_xyz_rpy_with_stats.py",
        "--csv", str(world_csv),
        "--output-dir", str(output_dir),
        "--plot", str(xyz_bias_plot),
    ]
    commands.append(run_command(cmd3, repo_root))

    cmd4 = [
        "python3", "apply_gaussian_filter.py",
        "--input", str(xyz_bias_corrected_csv),
        "--output", str(xyz_bias_filtered_csv),
        "--sigma-x", str(args.sigma_x),
        "--sigma-y", str(args.sigma_y),
        "--sigma-z", str(args.sigma_z),
    ]
    commands.append(run_command(cmd4, repo_root))

    print("\n" + "=" * 90)
    print("Creating final gaussian XYZ comparison plot...")
    print("=" * 90)
    metrics = create_gaussian_xyz_plot(xyz_bias_filtered_csv, gaussian_plot)
    print(f"Saved plot: {gaussian_plot}")

    bias_df = pd.read_csv(world_csv)
    biases = {
        "x": float((bias_df["optitrack_x"] - bias_df["vision_x"]).mean()),
        "y": float((bias_df["optitrack_y"] - bias_df["vision_y"]).mean()),
        "z": float((bias_df["optitrack_z"] - bias_df["vision_z"]).mean()),
    }

    files_used = [
        str(video_path),
        str(optitrack_csv),
        str((repo_root / "run_temporal_filtered_pipeline.py").resolve()),
        str((repo_root / "compare_vision_to_world_frame_fulltest.py").resolve()),
        str((repo_root / "compare_xyz_rpy_with_stats.py").resolve()),
        str((repo_root / "apply_gaussian_filter.py").resolve()),
        str((repo_root / "run_temporal_filter_gaussian_xyz_pipeline_fulltest.py").resolve()),
    ]

    write_report(
        report_path=report_md,
        run_name=args.run_name,
        video_path=str(video_path),
        optitrack_csv=str(optitrack_csv),
        output_dir=output_dir,
        commands=commands,
        files_used=files_used,
        metrics=metrics,
        biases=biases,
    )

    print("\n" + "=" * 90)
    print("PIPELINE COMPLETE")
    print("=" * 90)
    print(f"Output folder: {output_dir}")
    print(f"Main outputs:")
    print(f"  - {poses_csv}")
    print(f"  - {annotated_video}")
    print(f"  - {xyz_bias_filtered_csv}")
    print(f"  - {gaussian_plot}")
    print(f"  - {report_md}")


if __name__ == "__main__":
    main()

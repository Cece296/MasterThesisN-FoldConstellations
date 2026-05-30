#!/usr/bin/env python3
"""Apply Gaussian smoothing to bias-corrected pose data."""

import argparse

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d


def wrap_angle_deg(values):
    return ((values + 180.0) % 360.0) - 180.0


def filter_with_gaps(values, sigma):
    values = np.asarray(values, dtype=float)
    nan_mask = np.isnan(values)
    if np.all(nan_mask):
        return values

    indices = np.arange(len(values))
    valid_indices = indices[~nan_mask]
    if len(valid_indices) < 3:
        return values

    interpolated = np.interp(indices, valid_indices, values[~nan_mask])
    filtered = gaussian_filter1d(interpolated, sigma=sigma)
    filtered[nan_mask] = np.nan
    return filtered


def filter_angle_with_gaps(values_deg, sigma):
    values_deg = np.asarray(values_deg, dtype=float)
    nan_mask = np.isnan(values_deg)
    if np.all(nan_mask):
        return values_deg

    indices = np.arange(len(values_deg))
    valid_indices = indices[~nan_mask]
    if len(valid_indices) < 3:
        return values_deg

    interpolated = np.interp(indices, valid_indices, values_deg[~nan_mask])
    unwrapped = np.unwrap(np.radians(interpolated))
    filtered = wrap_angle_deg(np.degrees(gaussian_filter1d(unwrapped, sigma=sigma)))
    filtered[nan_mask] = np.nan
    return filtered


def mean_absolute_error(pred, truth):
    valid = ~(np.isnan(pred) | np.isnan(truth))
    if not np.any(valid):
        return np.nan
    return float(np.mean(np.abs(pred[valid] - truth[valid])))


def mean_absolute_angle_error(pred, truth):
    valid = ~(np.isnan(pred) | np.isnan(truth))
    if not np.any(valid):
        return np.nan
    return float(np.mean(np.abs(wrap_angle_deg(pred[valid] - truth[valid]))))


def print_improvement(label, before, after, unit):
    if np.isnan(before) or before == 0:
        print(f"  {label}: {before:.2f}{unit} -> {after:.2f}{unit}")
        return
    improvement = (1 - after / before) * 100
    print(f"  {label}: {before:.2f}{unit} -> {after:.2f}{unit} ({improvement:.1f}% improvement)")


def apply_gaussian_filter_to_poses(input_csv, output_csv, sigma_x=1.5, sigma_y=2.0, sigma_z=2.0):
    df = pd.read_csv(input_csv)

    x_col = "vision_x_corrected" if "vision_x_corrected" in df.columns else "vision_x"
    y_col = "vision_y_corrected" if "vision_y_corrected" in df.columns else "vision_y"
    z_col = "vision_z_corrected" if "vision_z_corrected" in df.columns else "vision_z"

    print("\n" + "=" * 80)
    print("APPLYING GAUSSIAN POSE FILTER")
    print("=" * 80)
    print(f"Total frames: {len(df)}")

    df["vision_x_filtered"] = filter_with_gaps(df[x_col].to_numpy(dtype=float), sigma_x)
    df["vision_y_filtered"] = filter_with_gaps(df[y_col].to_numpy(dtype=float), sigma_y)
    df["vision_z_filtered"] = filter_with_gaps(df[z_col].to_numpy(dtype=float), sigma_z)
    print(f"Position sigma: X={sigma_x}, Y={sigma_y}, Z={sigma_z}")

    has_rotation = all(
        col in df.columns
        for col in ("vision_roll_corrected", "vision_pitch_corrected", "vision_yaw_corrected")
    )
    if has_rotation:
        df["vision_roll_filtered"] = filter_angle_with_gaps(
            df["vision_roll_corrected"].to_numpy(dtype=float),
            sigma_x,
        )
        df["vision_pitch_filtered"] = filter_angle_with_gaps(
            df["vision_pitch_corrected"].to_numpy(dtype=float),
            sigma_y,
        )
        df["vision_yaw_filtered"] = filter_angle_with_gaps(
            df["vision_yaw_corrected"].to_numpy(dtype=float),
            sigma_z,
        )
        print(f"Rotation sigma: roll={sigma_x}, pitch={sigma_y}, yaw={sigma_z}")

    if all(col in df.columns for col in ("optitrack_x", "optitrack_y", "optitrack_z")):
        print("\nMAE vs OptiTrack")
        print_improvement(
            "X",
            mean_absolute_error(df[x_col], df["optitrack_x"]),
            mean_absolute_error(df["vision_x_filtered"], df["optitrack_x"]),
            " mm",
        )
        print_improvement(
            "Y",
            mean_absolute_error(df[y_col], df["optitrack_y"]),
            mean_absolute_error(df["vision_y_filtered"], df["optitrack_y"]),
            " mm",
        )
        print_improvement(
            "Z",
            mean_absolute_error(df[z_col], df["optitrack_z"]),
            mean_absolute_error(df["vision_z_filtered"], df["optitrack_z"]),
            " mm",
        )

    rotation_truth = ("optitrack_roll", "optitrack_pitch", "optitrack_yaw")
    if has_rotation and all(col in df.columns for col in rotation_truth):
        print("\nRotation MAE vs OptiTrack")
        for label, corrected, filtered, truth in (
            ("Roll", "vision_roll_corrected", "vision_roll_filtered", "optitrack_roll"),
            ("Pitch", "vision_pitch_corrected", "vision_pitch_filtered", "optitrack_pitch"),
            ("Yaw", "vision_yaw_corrected", "vision_yaw_filtered", "optitrack_yaw"),
        ):
            print_improvement(
                label,
                mean_absolute_angle_error(df[corrected], df[truth]),
                mean_absolute_angle_error(df[filtered], df[truth]),
                " deg",
            )

    df.to_csv(output_csv, index=False)
    print(f"\nFiltered data saved: {output_csv}")
    return df


def main():
    parser = argparse.ArgumentParser(description="Apply Gaussian smoothing to corrected pose data")
    parser.add_argument("--input", required=True, help="Input CSV with corrected positions")
    parser.add_argument("--output", required=True, help="Output CSV with filtered positions")
    parser.add_argument("--sigma-x", type=float, default=1.5)
    parser.add_argument("--sigma-y", type=float, default=2.0)
    parser.add_argument("--sigma-z", type=float, default=2.0)
    args = parser.parse_args()

    apply_gaussian_filter_to_poses(
        args.input,
        args.output,
        sigma_x=args.sigma_x,
        sigma_y=args.sigma_y,
        sigma_z=args.sigma_z,
    )


if __name__ == "__main__":
    main()

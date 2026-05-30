#!/usr/bin/env python3
"""
Compare vision and OptiTrack poses per-axis over time with bias correction.
Includes position (XYZ) and rotation (RPY) with MAE, RMSE, and STD metrics.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from scipy.spatial.transform import Rotation as SciRot
import argparse
import os


def load_world_frame_comparison(csv_path):
    """Load the world frame comparison CSV."""
    df = pd.read_csv(csv_path)
    return df


def compute_metrics(vision_vals, optitrack_vals):
    """
    Compute bias, corrected values, and all error metrics.
    
    Returns:
        bias: mean offset (optitrack - vision)
        corrected_vision: vision values with bias removed
        corrected_error: error after bias correction
        stats_before: (mae, rmse, mean, std) before correction
        stats_after: (mae, rmse, mean, std) after correction
        error_before: raw error
        valid: validity mask
    """
    # Remove NaN values
    valid = ~(np.isnan(vision_vals) | np.isnan(optitrack_vals))
    vision_clean = vision_vals[valid]
    optitrack_clean = optitrack_vals[valid]
    
    if len(vision_clean) == 0:
        return None, None, None, None, None, None, None
    
    # Bias = what we need to add to vision to match optitrack
    bias = np.mean(optitrack_clean - vision_clean)
    
    # Apply bias correction
    corrected_vision = vision_clean + bias
    corrected_error = optitrack_clean - corrected_vision
    
    # Compute metrics before correction
    error_before = vision_clean - optitrack_clean
    mae_before = np.mean(np.abs(error_before))
    rmse_before = np.sqrt(np.mean(error_before**2))
    mean_before = np.mean(error_before)
    std_before = np.std(error_before)
    
    # Compute metrics after correction
    mae_after = np.mean(np.abs(corrected_error))
    rmse_after = np.sqrt(np.mean(corrected_error**2))
    mean_after = np.mean(corrected_error)
    std_after = np.std(corrected_error)
    
    return bias, corrected_vision, corrected_error, (mae_before, rmse_before, mean_before, std_before), (mae_after, rmse_after, mean_after, std_after), error_before, valid


def wrap_angle_deg(values):
    """Wrap angles to [-180, 180)."""
    return ((values + 180.0) % 360.0) - 180.0


def compute_angle_metrics(vision_vals, optitrack_vals):
    """Compute circular bias correction and error stats for angular data in degrees."""
    valid = ~(np.isnan(vision_vals) | np.isnan(optitrack_vals))
    vision_clean = vision_vals[valid]
    optitrack_clean = optitrack_vals[valid]

    if len(vision_clean) == 0:
        return None, None, None, None, None, None, None

    # Circular error from vision to optitrack in [-180, 180)
    raw_error = wrap_angle_deg(optitrack_clean - vision_clean)

    # Circular mean error is the robust angular bias to add to vision.
    raw_error_rad = np.radians(raw_error)
    sin_mean = np.mean(np.sin(raw_error_rad))
    cos_mean = np.mean(np.cos(raw_error_rad))
    bias = np.degrees(np.arctan2(sin_mean, cos_mean))

    corrected_vision = wrap_angle_deg(vision_clean + bias)

    error_before = wrap_angle_deg(vision_clean - optitrack_clean)
    corrected_error = wrap_angle_deg(corrected_vision - optitrack_clean)

    mae_before = np.mean(np.abs(error_before))
    rmse_before = np.sqrt(np.mean(error_before ** 2))
    mean_before = np.mean(error_before)
    std_before = np.std(error_before)

    mae_after = np.mean(np.abs(corrected_error))
    rmse_after = np.sqrt(np.mean(corrected_error ** 2))
    mean_after = np.mean(corrected_error)
    std_after = np.std(corrected_error)

    return (
        bias,
        corrected_vision,
        corrected_error,
        (mae_before, rmse_before, mean_before, std_before),
        (mae_after, rmse_after, mean_after, std_after),
        error_before,
        valid,
    )


def rotation_to_rpy_zyx(rotation):
    """Convert scipy Rotation object(s) to roll/pitch/yaw degrees."""
    euler_ypr = rotation.as_euler('zyx', degrees=True)
    if euler_ypr.ndim == 1:
        return np.array([euler_ypr[2], euler_ypr[1], euler_ypr[0]])
    return euler_ypr[:, [2, 1, 0]]


def quaternion_columns_available(df):
    required = [
        'vision_quat_x', 'vision_quat_y', 'vision_quat_z', 'vision_quat_w',
        'optitrack_quat_x', 'optitrack_quat_y', 'optitrack_quat_z', 'optitrack_quat_w',
    ]
    return all(c in df.columns for c in required)


def compute_quaternion_rotation_metrics(df):
    """Correct rotation by one mean quaternion delta, then expose Euler errors for plots."""
    vision_quat = df[['vision_quat_x', 'vision_quat_y', 'vision_quat_z', 'vision_quat_w']].to_numpy(dtype=float)
    optitrack_quat = df[['optitrack_quat_x', 'optitrack_quat_y', 'optitrack_quat_z', 'optitrack_quat_w']].to_numpy(dtype=float)

    vision_norm = np.linalg.norm(vision_quat, axis=1)
    optitrack_norm = np.linalg.norm(optitrack_quat, axis=1)
    valid = (
        np.isfinite(vision_quat).all(axis=1)
        & np.isfinite(optitrack_quat).all(axis=1)
        & (vision_norm > 1e-9)
        & (optitrack_norm > 1e-9)
    )
    if not np.any(valid):
        return None

    vision_quat = vision_quat[valid] / vision_norm[valid, None]
    optitrack_quat = optitrack_quat[valid] / optitrack_norm[valid, None]

    vision_rot = SciRot.from_quat(vision_quat)
    optitrack_rot = SciRot.from_quat(optitrack_quat)
    delta_rot = optitrack_rot * vision_rot.inv()
    mean_delta = delta_rot.mean()
    corrected_rot = mean_delta * vision_rot

    vision_rpy_valid = rotation_to_rpy_zyx(vision_rot)
    optitrack_rpy_valid = rotation_to_rpy_zyx(optitrack_rot)
    corrected_rpy = rotation_to_rpy_zyx(corrected_rot)
    bias_rpy = rotation_to_rpy_zyx(mean_delta)

    vision_rpy = np.full((len(df), 3), np.nan)
    optitrack_rpy = np.full((len(df), 3), np.nan)
    vision_rpy[valid] = vision_rpy_valid
    optitrack_rpy[valid] = optitrack_rpy_valid

    results = {}
    for axis_idx, axis_name in enumerate(('roll', 'pitch', 'yaw')):
        error_before = wrap_angle_deg(vision_rpy_valid[:, axis_idx] - optitrack_rpy_valid[:, axis_idx])
        corrected_error = wrap_angle_deg(corrected_rpy[:, axis_idx] - optitrack_rpy_valid[:, axis_idx])
        stats_before = (
            np.mean(np.abs(error_before)),
            np.sqrt(np.mean(error_before ** 2)),
            np.mean(error_before),
            np.std(error_before),
        )
        stats_after = (
            np.mean(np.abs(corrected_error)),
            np.sqrt(np.mean(corrected_error ** 2)),
            np.mean(corrected_error),
            np.std(corrected_error),
        )
        results[axis_name] = (
            bias_rpy[axis_idx],
            corrected_rpy[:, axis_idx],
            corrected_error,
            stats_before,
            stats_after,
            error_before,
            valid,
        )

    return vision_rpy, optitrack_rpy, results


def add_metric_box(ax, stats, unit):
    """Draw a compact after-correction summary box.

    The displayed mean is the mean absolute error. The signed mean residual is
    still kept in the printed table, but after bias correction it trends toward
    zero by construction and is less useful on the graph.
    """
    if stats is None:
        return
    mae, rmse, _, std = stats
    stats_text = f"RMSE {rmse:.2f}{unit}\nMean {mae:.2f}{unit}\nStd  {std:.2f}{unit}"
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


def create_per_axis_comparison(comparison_csv, output_dir, output_plot):
    """Create per-axis comparison with bias correction for position and rotation."""
    
    # Load data
    df = load_world_frame_comparison(comparison_csv)
    
    print("\n" + "="*90)
    print("PER-AXIS COMPARISON WITH BIAS CORRECTION (Position + Rotation)")
    print("="*90)
    
    # Extract columns
    time = df['time'].values if 'time' in df.columns else np.arange(len(df))
    
    # Get position data
    vision_x = df['vision_x'].values
    vision_y = df['vision_y'].values
    vision_z = df['vision_z'].values
    
    optitrack_x = df['optitrack_x'].values
    optitrack_y = df['optitrack_y'].values
    optitrack_z = df['optitrack_z'].values
    
    # Extract rotation data if available (supports both legacy and world-frame column names).
    vision_roll_col = 'vision_roll_world' if 'vision_roll_world' in df.columns else 'vision_roll'
    vision_pitch_col = 'vision_pitch_world' if 'vision_pitch_world' in df.columns else 'vision_pitch'
    vision_yaw_col = 'vision_yaw_world' if 'vision_yaw_world' in df.columns else 'vision_yaw'

    vision_roll = df[vision_roll_col].values if vision_roll_col in df.columns else np.full_like(vision_x, np.nan)
    vision_pitch = df[vision_pitch_col].values if vision_pitch_col in df.columns else np.full_like(vision_x, np.nan)
    vision_yaw = df[vision_yaw_col].values if vision_yaw_col in df.columns else np.full_like(vision_x, np.nan)

    optitrack_roll = df['optitrack_roll'].values if 'optitrack_roll' in df.columns else np.full_like(vision_x, np.nan)
    optitrack_pitch = df['optitrack_pitch'].values if 'optitrack_pitch' in df.columns else np.full_like(vision_x, np.nan)
    optitrack_yaw = df['optitrack_yaw'].values if 'optitrack_yaw' in df.columns else np.full_like(vision_x, np.nan)

    quaternion_rotation_metrics = None
    if quaternion_columns_available(df):
        quaternion_rotation_metrics = compute_quaternion_rotation_metrics(df)
        if quaternion_rotation_metrics is not None:
            vision_rpy_from_quat, optitrack_rpy_from_quat, rotation_results = quaternion_rotation_metrics
            vision_roll, vision_pitch, vision_yaw = vision_rpy_from_quat.T
            optitrack_roll, optitrack_pitch, optitrack_yaw = optitrack_rpy_from_quat.T
            print("Using quaternion mean rotation correction; Euler angles are only used for plotting/statistics.")
    
    # Compute metrics for position axes
    bias_x, corrected_vision_x, corrected_error_x, stats_x_before, stats_x_after, error_x_before, valid_x = \
        compute_metrics(vision_x, optitrack_x)
    bias_y, corrected_vision_y, corrected_error_y, stats_y_before, stats_y_after, error_y_before, valid_y = \
        compute_metrics(vision_y, optitrack_y)
    bias_z, corrected_vision_z, corrected_error_z, stats_z_before, stats_z_after, error_z_before, valid_z = \
        compute_metrics(vision_z, optitrack_z)
    
    # Compute rotation metrics. Prefer quaternion correction when available,
    # then convert to Euler angles only for human-readable plots/statistics.
    if quaternion_rotation_metrics is not None:
        bias_roll, corrected_vision_roll, corrected_error_roll, stats_roll_before, stats_roll_after, error_roll_before, valid_roll = rotation_results['roll']
        bias_pitch, corrected_vision_pitch, corrected_error_pitch, stats_pitch_before, stats_pitch_after, error_pitch_before, valid_pitch = rotation_results['pitch']
        bias_yaw, corrected_vision_yaw, corrected_error_yaw, stats_yaw_before, stats_yaw_after, error_yaw_before, valid_yaw = rotation_results['yaw']
    else:
        bias_roll, corrected_vision_roll, corrected_error_roll, stats_roll_before, stats_roll_after, error_roll_before, valid_roll = \
            compute_angle_metrics(vision_roll, optitrack_roll)
        bias_pitch, corrected_vision_pitch, corrected_error_pitch, stats_pitch_before, stats_pitch_after, error_pitch_before, valid_pitch = \
            compute_angle_metrics(vision_pitch, optitrack_pitch)
        bias_yaw, corrected_vision_yaw, corrected_error_yaw, stats_yaw_before, stats_yaw_after, error_yaw_before, valid_yaw = \
            compute_angle_metrics(vision_yaw, optitrack_yaw)
    
    # Print detailed statistics
    print("\n" + "="*90)
    print("POSITION AXES (mm)")
    print("="*90)
    print(f"{'Axis':<8} {'Bias':<12} {'MAE Before':<12} {'MAE After':<12} {'RMSE Before':<12} {'RMSE After':<12} {'Mean Before':<12} {'Mean After':<12} {'Std Before':<12} {'Std After':<12}")
    print("-" * 90)
    
    positions = [
        ('X', bias_x, stats_x_before, stats_x_after),
        ('Y', bias_y, stats_y_before, stats_y_after),
        ('Z', bias_z, stats_z_before, stats_z_after),
    ]
    
    for axis, bias, stats_before, stats_after in positions:
        if bias is not None:
            mae_before, rmse_before, mean_before, std_before = stats_before
            mae_after, rmse_after, mean_after, std_after = stats_after
            print(f"{axis:<8} {bias:>10.2f}  {mae_before:>10.2f}  {mae_after:>10.2f}  {rmse_before:>10.2f}  {rmse_after:>10.2f}  {mean_before:>10.2f}  {mean_after:>10.2f}  {std_before:>10.2f}  {std_after:>10.2f}")
    
    print("\n" + "="*90)
    print("ROTATION AXES (degrees)")
    print("="*90)
    
    rotations = [
        ('Roll', bias_roll, stats_roll_before, stats_roll_after),
        ('Pitch', bias_pitch, stats_pitch_before, stats_pitch_after),
        ('Yaw', bias_yaw, stats_yaw_before, stats_yaw_after),
    ]
    
    # Check if rotation data exists
    has_rotation = any(bias is not None for axis, bias, _, _ in rotations)
    
    if has_rotation:
        print(f"{'Axis':<8} {'Bias':<12} {'MAE Before':<12} {'MAE After':<12} {'RMSE Before':<12} {'RMSE After':<12} {'Mean Before':<12} {'Mean After':<12} {'Std Before':<12} {'Std After':<12}")
        print("-" * 90)
        for axis, bias, stats_before, stats_after in rotations:
            if bias is not None and stats_before is not None:
                mae_before, rmse_before, mean_before, std_before = stats_before
                mae_after, rmse_after, mean_after, std_after = stats_after
                print(f"{axis:<8} {bias:>10.2f}deg  {mae_before:>10.2f}deg  {mae_after:>10.2f}deg  {rmse_before:>10.2f}deg  {rmse_after:>10.2f}deg  {mean_before:>10.2f}deg  {mean_after:>10.2f}deg  {std_before:>10.2f}deg  {std_after:>10.2f}deg")
    else:
        print("(Rotation data not available in comparison CSV)")
    
    # Determine which axes to plot
    axes_data = [
        # (axis_name, vision, optitrack, bias, corrected_vision, corrected_error, error_before, valid_mask, stats_before, stats_after, unit)
        ('X Position', vision_x, optitrack_x, bias_x, corrected_vision_x, corrected_error_x, error_x_before, valid_x, stats_x_before, stats_x_after, 'mm'),
        ('Y Position', vision_y, optitrack_y, bias_y, corrected_vision_y, corrected_error_y, error_y_before, valid_y, stats_y_before, stats_y_after, 'mm'),
        ('Z Position', vision_z, optitrack_z, bias_z, corrected_vision_z, corrected_error_z, error_z_before, valid_z, stats_z_before, stats_z_after, 'mm'),
    ]
    
    # Add rotation axes only if available
    if has_rotation:
        axes_data.extend([
            ('Roll', vision_roll, optitrack_roll, bias_roll, corrected_vision_roll, corrected_error_roll, error_roll_before, valid_roll, stats_roll_before, stats_roll_after, 'deg'),
            ('Pitch', vision_pitch, optitrack_pitch, bias_pitch, corrected_vision_pitch, corrected_error_pitch, error_pitch_before, valid_pitch, stats_pitch_before, stats_pitch_after, 'deg'),
            ('Yaw', vision_yaw, optitrack_yaw, bias_yaw, corrected_vision_yaw, corrected_error_yaw, error_yaw_before, valid_yaw, stats_yaw_before, stats_yaw_after, 'deg'),
        ])
    
    # Create comprehensive visualization
    n_rows = len(axes_data)
    fig = plt.figure(figsize=(20, 4 + n_rows * 2.5))
    gs = GridSpec(n_rows, 3, figure=fig, hspace=0.35, wspace=0.3)
    
    # Remove NaN for plotting
    valid = ~(np.isnan(time))
    time_plot = time[valid]
    
    for row_idx, axis_data in enumerate(axes_data):
        axis_name, vision, optitrack, bias, corrected_vision, corrected_error, error_before, valid_mask, stats_before, stats_after, unit = axis_data
        
        # Skip if no valid data
        if bias is None or stats_before is None:
            continue
            
        mae_before, rmse_before, mean_before, std_before = stats_before
        mae_after, rmse_after, mean_after, std_after = stats_after
        
        # Column 0: Time series
        ax = fig.add_subplot(gs[row_idx, 0])
        ax.plot(time_plot[valid_mask], vision[valid_mask], 'b-', label='Vision (raw)', alpha=0.6, linewidth=1.2)
        ax.plot(time_plot[valid_mask], optitrack[valid_mask], 'r-', label='OptiTrack (truth)', alpha=0.6, linewidth=1.2)
        if corrected_vision is not None:
            ax.plot(time_plot[valid_mask], corrected_vision, 'g--', label=f'Vision (corr. +{bias:.1f}{unit})', alpha=0.7, linewidth=1.5)
        ax.set_xlabel('Time (s)', fontsize=10, fontweight='bold')
        ax.set_ylabel(f'{axis_name} ({unit})', fontsize=10, fontweight='bold')
        ax.set_title(f'{axis_name}: Bias={bias:.1f}{unit}', fontsize=11, fontweight='bold')
        ax.legend(loc='best', fontsize=8)
        ax.grid(True, alpha=0.3)
        add_metric_box(ax, stats_after, unit)
        
        # Column 1: Error over time
        ax = fig.add_subplot(gs[row_idx, 1])
        ax.plot(time_plot[valid_mask], error_before, 'r-', label='Error (before)', alpha=0.7, linewidth=1.2)
        if corrected_error is not None:
            ax.plot(time_plot[valid_mask], corrected_error, 'g-', label='Error (after)', alpha=0.7, linewidth=1.2)
        ax.axhline(y=0, color='k', linestyle='--', alpha=0.3, linewidth=0.8)
        ax.set_xlabel('Time (s)', fontsize=10, fontweight='bold')
        ax.set_ylabel(f'Error ({unit})', fontsize=10, fontweight='bold')
        ax.set_title(f'{axis_name} Error Over Time', fontsize=11, fontweight='bold')
        ax.legend(loc='best', fontsize=8)
        ax.grid(True, alpha=0.3)
        add_metric_box(ax, stats_after, unit)
        
        # Column 2: Error distribution + statistics
        ax = fig.add_subplot(gs[row_idx, 2])
        ax.hist(error_before, bins=20, alpha=0.5, label='Before', edgecolor='r', color='r')
        if corrected_error is not None:
            ax.hist(corrected_error, bins=20, alpha=0.5, label='After', edgecolor='g', color='g')
        ax.axvline(x=0, color='k', linestyle='--', alpha=0.3, linewidth=0.8)
        ax.set_xlabel(f'Error ({unit})', fontsize=10, fontweight='bold')
        ax.set_ylabel('Frequency', fontsize=10, fontweight='bold')
        ax.set_title(f'{axis_name} Error Distribution', fontsize=11, fontweight='bold')
        ax.legend(loc='best', fontsize=8)
        ax.grid(True, alpha=0.3)
        
        # Add statistics text box
        stats_text = f"""Before Correction:
MAE={mae_before:.2f}, RMSE={rmse_before:.2f}
Mean={mae_before:.2f}
Std={std_before:.2f}

After Correction:
MAE={mae_after:.2f}, RMSE={rmse_after:.2f}
Mean={mae_after:.2f}
Std={std_after:.2f}

Improvement:
MAE: {(1 - mae_after/mae_before)*100:.1f}%
RMSE: {(1 - rmse_after/rmse_before)*100:.1f}%"""
        
        ax.text(0.98, 0.02, stats_text, transform=ax.transAxes, fontsize=7.5, 
               verticalalignment='bottom', horizontalalignment='right',
               bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.6), family='monospace')
    
    plt.suptitle(f'Vision vs OptiTrack: Per-Axis Comparison with Bias Correction\n(Position{"+ Rotation" if has_rotation else ""} with MAE, RMSE, Mean, STD)', 
                 fontsize=14, fontweight='bold', y=0.997)
    
    plt.savefig(output_plot, dpi=150, bbox_inches='tight')
    print(f"\nPlot saved: {output_plot}")
    plt.close()
    
    # Save corrected data while preserving original frame/time alignment.
    # Only rows with valid vision+optitrack pairs get corrected values.
    output_csv = output_plot.replace('.png', '_corrected.csv')
    corrected_df = df.copy()

    if corrected_vision_x is not None:
        corrected_df['vision_x_corrected'] = np.nan
        corrected_df.loc[valid_x, 'vision_x_corrected'] = corrected_vision_x
    if corrected_vision_y is not None:
        corrected_df['vision_y_corrected'] = np.nan
        corrected_df.loc[valid_y, 'vision_y_corrected'] = corrected_vision_y
    if corrected_vision_z is not None:
        corrected_df['vision_z_corrected'] = np.nan
        corrected_df.loc[valid_z, 'vision_z_corrected'] = corrected_vision_z

    if corrected_vision_roll is not None:
        corrected_df['vision_roll_corrected'] = np.nan
        corrected_df.loc[valid_roll, 'vision_roll_corrected'] = corrected_vision_roll
    if corrected_vision_pitch is not None:
        corrected_df['vision_pitch_corrected'] = np.nan
        corrected_df.loc[valid_pitch, 'vision_pitch_corrected'] = corrected_vision_pitch
    if corrected_vision_yaw is not None:
        corrected_df['vision_yaw_corrected'] = np.nan
        corrected_df.loc[valid_yaw, 'vision_yaw_corrected'] = corrected_vision_yaw
    
    corrected_df.to_csv(output_csv, index=False)
    print(f"Corrected data saved: {output_csv}")
    
    # Print calibration values for use in other scripts
    print("\n" + "="*90)
    print("CALIBRATION VALUES (use these to correct future poses):")
    print("="*90)
    print(f"\nPosition offsets (mm):")
    print(f"  X: {bias_x:.2f}")
    print(f"  Y: {bias_y:.2f}")
    print(f"  Z: {bias_z:.2f}")
    if bias_roll is not None and not np.isnan(bias_roll):
        print(f"\nRotation offsets (degrees):")
        print(f"  Roll:  {bias_roll:.2f} deg")
        print(f"  Pitch: {bias_pitch:.2f} deg")
        print(f"  Yaw:   {bias_yaw:.2f} deg")
    print("\nPython code to apply correction:")
    print(f"  position_offset = np.array([{bias_x:.2f}, {bias_y:.2f}, {bias_z:.2f}])")
    if bias_roll is not None and not np.isnan(bias_roll):
        print(f"  rotation_offset = np.array([{bias_roll:.2f}, {bias_pitch:.2f}, {bias_yaw:.2f}])  # degrees")
    print(f"  corrected_pose = vision_pose + offset")
    print()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Compare XYZ + RPY axes with bias correction and error metrics')
    parser.add_argument('--csv', type=str, default='temporalfilter/world_frame_comparison.csv',
                       help='World frame comparison CSV')
    parser.add_argument('--output-dir', type=str, default='temporalfilter',
                       help='Output directory')
    parser.add_argument('--plot', type=str, default='temporalfilter/xyz_rpy_bias_analysis.png',
                       help='Output plot path')
    
    args = parser.parse_args()
    
    os.makedirs(args.output_dir, exist_ok=True)
    create_per_axis_comparison(args.csv, args.output_dir, args.plot)

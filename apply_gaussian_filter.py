#!/usr/bin/env python3
"""
Apply optimized Gaussian filtering to corrected pose data.
Includes XYZ position smoothing and optional RPY angle smoothing.
"""

import pandas as pd
import numpy as np
from scipy.ndimage import gaussian_filter1d
import argparse
import os


def apply_gaussian_filter_to_poses(input_csv, output_csv, sigma_x=1.5, sigma_y=2.0, sigma_z=2.0):
    """Apply Gaussian filtering to corrected position and rotation data."""
    
    df = pd.read_csv(input_csv)
    
    print("\n" + "="*80)
    print("APPLYING GAUSSIAN POSE FILTER")
    print("="*80)
    
    # Get corrected position data
    vision_x = df['vision_x_corrected'].values if 'vision_x_corrected' in df.columns else df['vision_x'].values
    vision_y = df['vision_y_corrected'].values if 'vision_y_corrected' in df.columns else df['vision_y'].values
    vision_z = df['vision_z_corrected'].values if 'vision_z_corrected' in df.columns else df['vision_z'].values
    
    print(f"\nInput data:")
    print(f"  Total frames: {len(df)}")
    print(f"  Valid X positions: {(~np.isnan(vision_x)).sum()}")
    print(f"  Valid Y positions: {(~np.isnan(vision_y)).sum()}")
    print(f"  Valid Z positions: {(~np.isnan(vision_z)).sum()}")
    
    # Apply Gaussian filters with per-axis parameters
    print(f"\nApplying Gaussian filters:")
    print(f"  X-axis σ = {sigma_x}")
    print(f"  Y-axis σ = {sigma_y}")
    print(f"  Z-axis σ = {sigma_z}")
    
    # Handle NaN by replacing with interpolation temporarily
    def filter_with_nan_handling(data, sigma):
        """Apply Gaussian filter while preserving NaN regions."""
        nan_mask = np.isnan(data)
        if np.all(nan_mask):
            return data
        
        # Interpolate NaN values temporarily
        indices = np.arange(len(data))
        valid_indices = indices[~nan_mask]
        valid_data = data[~nan_mask]
        
        if len(valid_data) < 3:  # Not enough data to filter
            return data
        
        # Interpolate NaN regions
        interp_data = np.interp(indices, valid_indices, valid_data)
        
        # Apply filter
        filtered = gaussian_filter1d(interp_data, sigma=sigma)
        
        # Restore NaN regions
        filtered[nan_mask] = np.nan
        
        return filtered

    def wrap_angle_deg(data):
        return ((data + 180.0) % 360.0) - 180.0

    def filter_angle_with_nan_handling(data_deg, sigma):
        """Filter angular sequence with unwrap->filter->rewrap while preserving NaN."""
        nan_mask = np.isnan(data_deg)
        if np.all(nan_mask):
            return data_deg

        indices = np.arange(len(data_deg))
        valid_indices = indices[~nan_mask]
        valid_data = data_deg[~nan_mask]
        if len(valid_data) < 3:
            return data_deg

        interp_data = np.interp(indices, valid_indices, valid_data)
        unwrapped_rad = np.unwrap(np.radians(interp_data))
        filtered_unwrapped_rad = gaussian_filter1d(unwrapped_rad, sigma=sigma)
        filtered = wrap_angle_deg(np.degrees(filtered_unwrapped_rad))
        filtered[nan_mask] = np.nan
        return filtered
    
    vision_x_filtered = filter_with_nan_handling(vision_x, sigma_x)
    vision_y_filtered = filter_with_nan_handling(vision_y, sigma_y)
    vision_z_filtered = filter_with_nan_handling(vision_z, sigma_z)
    
    print(f"  ✓ Filters applied successfully")
    
    # Add filtered columns to dataframe
    df['vision_x_filtered'] = vision_x_filtered
    df['vision_y_filtered'] = vision_y_filtered
    df['vision_z_filtered'] = vision_z_filtered

    # Optional rotation smoothing if corrected rotation columns exist.
    has_rot = all(c in df.columns for c in ['vision_roll_corrected', 'vision_pitch_corrected', 'vision_yaw_corrected'])
    if has_rot:
        roll_corr = df['vision_roll_corrected'].values.astype(float)
        pitch_corr = df['vision_pitch_corrected'].values.astype(float)
        yaw_corr = df['vision_yaw_corrected'].values.astype(float)

        print(f"\nApplying Gaussian filters to rotation:")
        print(f"  Roll σ = {sigma_x}")
        print(f"  Pitch σ = {sigma_y}")
        print(f"  Yaw σ = {sigma_z}")

        roll_filt = filter_angle_with_nan_handling(roll_corr, sigma_x)
        pitch_filt = filter_angle_with_nan_handling(pitch_corr, sigma_y)
        yaw_filt = filter_angle_with_nan_handling(yaw_corr, sigma_z)

        df['vision_roll_filtered'] = roll_filt
        df['vision_pitch_filtered'] = pitch_filt
        df['vision_yaw_filtered'] = yaw_filt
    
    # Compute error reduction if ground truth available
    if 'optitrack_x' in df.columns:
        optitrack_x = df['optitrack_x'].values
        optitrack_y = df['optitrack_y'].values
        optitrack_z = df['optitrack_z'].values
        
        def compute_mae(pred, truth):
            valid = ~(np.isnan(pred) | np.isnan(truth))
            if valid.sum() == 0:
                return np.nan
            return np.mean(np.abs(pred[valid] - truth[valid]))

        def wrap_angle_deg(data):
            return ((data + 180.0) % 360.0) - 180.0

        def compute_mae_angle(pred_deg, truth_deg):
            valid = ~(np.isnan(pred_deg) | np.isnan(truth_deg))
            if valid.sum() == 0:
                return np.nan
            err = wrap_angle_deg(pred_deg[valid] - truth_deg[valid])
            return np.mean(np.abs(err))
        
        # Before filtering
        mae_x_before = compute_mae(vision_x, optitrack_x)
        mae_y_before = compute_mae(vision_y, optitrack_y)
        mae_z_before = compute_mae(vision_z, optitrack_z)
        
        # After filtering
        mae_x_after = compute_mae(vision_x_filtered, optitrack_x)
        mae_y_after = compute_mae(vision_y_filtered, optitrack_y)
        mae_z_after = compute_mae(vision_z_filtered, optitrack_z)
        
        print(f"\nError metrics (MAE vs OptiTrack):")
        print(f"  X: {mae_x_before:.2f} mm → {mae_x_after:.2f} mm ({(1-mae_x_after/mae_x_before)*100:.1f}% improvement)")
        print(f"  Y: {mae_y_before:.2f} mm → {mae_y_after:.2f} mm ({(1-mae_y_after/mae_y_before)*100:.1f}% improvement)")
        print(f"  Z: {mae_z_before:.2f} mm → {mae_z_after:.2f} mm ({(1-mae_z_after/mae_z_before)*100:.1f}% improvement)")
        
        # 3D error
        error_before_3d = np.sqrt((vision_x - optitrack_x)**2 + 
                                  (vision_y - optitrack_y)**2 + 
                                  (vision_z - optitrack_z)**2)
        error_after_3d = np.sqrt((vision_x_filtered - optitrack_x)**2 + 
                                 (vision_y_filtered - optitrack_y)**2 + 
                                 (vision_z_filtered - optitrack_z)**2)
        
        valid_3d = ~(np.isnan(error_before_3d) | np.isnan(error_after_3d))
        mae_3d_before = np.mean(error_before_3d[valid_3d])
        mae_3d_after = np.mean(error_after_3d[valid_3d])
        
        print(f"  3D Distance: {mae_3d_before:.2f} mm → {mae_3d_after:.2f} mm ({(1-mae_3d_after/mae_3d_before)*100:.1f}% improvement)")

        if has_rot and all(c in df.columns for c in ['optitrack_roll', 'optitrack_pitch', 'optitrack_yaw']):
            opt_roll = df['optitrack_roll'].values.astype(float)
            opt_pitch = df['optitrack_pitch'].values.astype(float)
            opt_yaw = df['optitrack_yaw'].values.astype(float)

            mae_roll_before = compute_mae_angle(roll_corr, opt_roll)
            mae_pitch_before = compute_mae_angle(pitch_corr, opt_pitch)
            mae_yaw_before = compute_mae_angle(yaw_corr, opt_yaw)

            mae_roll_after = compute_mae_angle(df['vision_roll_filtered'].values.astype(float), opt_roll)
            mae_pitch_after = compute_mae_angle(df['vision_pitch_filtered'].values.astype(float), opt_pitch)
            mae_yaw_after = compute_mae_angle(df['vision_yaw_filtered'].values.astype(float), opt_yaw)

            print(f"\nRotation error metrics (MAE vs OptiTrack):")
            print(f"  Roll:  {mae_roll_before:.2f}° → {mae_roll_after:.2f}°")
            print(f"  Pitch: {mae_pitch_before:.2f}° → {mae_pitch_after:.2f}°")
            print(f"  Yaw:   {mae_yaw_before:.2f}° → {mae_yaw_after:.2f}°")
    
    # Save output
    df.to_csv(output_csv, index=False)
    print(f"\n✓ Filtered data saved: {output_csv}")
    
    return df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Apply Gaussian filter to corrected position data')
    parser.add_argument('--input', type=str, help='Input CSV with corrected positions')
    parser.add_argument('--output', type=str, help='Output CSV with filtered positions')
    parser.add_argument('--sigma-x', type=float, default=1.5, help='Gaussian sigma for X axis')
    parser.add_argument('--sigma-y', type=float, default=2.0, help='Gaussian sigma for Y axis')
    parser.add_argument('--sigma-z', type=float, default=2.0, help='Gaussian sigma for Z axis')
    
    args = parser.parse_args()
    
    if not args.input or not args.output:
        print("Usage: python3 apply_gaussian_filter.py --input <input.csv> --output <output.csv>")
        print("       [--sigma-x <val>] [--sigma-y <val>] [--sigma-z <val>]")
        exit(1)
    
    apply_gaussian_filter_to_poses(args.input, args.output, 
                                   sigma_x=args.sigma_x, 
                                   sigma_y=args.sigma_y, 
                                   sigma_z=args.sigma_z)

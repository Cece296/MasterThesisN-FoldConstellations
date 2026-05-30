#!/usr/bin/env python3
"""
Convert temporal filtered poses from camera-relative to world frame,
then compare with OptiTrack drone ground truth.
"""

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.spatial.transform import Rotation as SciRot
from scipy.signal import correlate
from scipy.interpolate import interp1d

sys.path.insert(0, str(Path(__file__).parent / "master-thesis-drone-markers"))

# Tello temporal-filter comparison should follow the same convention as the
# phone comparison: the detected config chooses the matching OptiTrack
# constellation rigid body, then a config-specific calibrated transform maps
# the PnP camera-relative pose into the target body (tellodrone here).
TELLO_TEMPLATE_TO_OPTITRACK_ROTATIONS = {
    2: np.eye(3, dtype=float),
    3: np.eye(3, dtype=float),
}

# Fitted from the fullTest temporal 3fold_23 runs using:
#   tellodrone_world - constellation_world ~= R @ camera_relative_from_solvePnP + t
# This keeps the marker placement/origin handling aligned with the phone method,
# while the comparison target remains the Tello rigid body.
TELLO_CONFIG_TO_DRONE_RELATIVE_TRANSFORMS = {
    2: {
        "rotation": np.array([
            [-0.9957222957883926, 0.0787213808351689, -0.04837410329191749],
            [-0.0624241275302987, -0.9591463497225493, -0.27593750762806946],
            [-0.06812002621824079, -0.2717374173964896, 0.959957518859409],
        ], dtype=float),
        "translation": np.array([
            -877.3416779416797,
            0.26679879069058643,
            222.1115318924633,
        ], dtype=float),
    },
    3: {
        "rotation": np.array([
            [-0.4036461984334992, -0.6986139624496064, -0.5907692256377652],
            [0.773547469415898, -0.605401177140212, 0.18738657176411033],
            [-0.4885632600292869, -0.38135016217081397, 0.7847789464313178],
        ], dtype=float),
        "translation": np.array([
            -510.9245094220248,
            619.1013010035641,
            -377.40968350196704,
        ], dtype=float),
    },
}

# Orientation-only corrections, also config-specific. Position and orientation
# need separate calibration just like the phone pipeline; using the position
# matrix as the whole attitude transform leaves a large yaw/roll residual.
TELLO_CONFIG_ORIENTATION_CORRECTIONS = {
    2: SciRot.from_quat([
        -0.5259076932033715,
        -0.1472554653975306,
        0.8375983808943668,
        -0.012879381320559033,
    ]).as_matrix(),
    3: SciRot.from_quat([
        0.7727221322805722,
        -0.19704324928658093,
        -0.48282421042682483,
        0.3618773908661131,
    ]).as_matrix(),
}


def euler_zyx_to_rotation_matrix(roll_deg, pitch_deg, yaw_deg):
    """Convert roll/pitch/yaw in ZYX convention to a rotation matrix."""
    roll = np.radians(roll_deg)
    pitch = np.radians(pitch_deg)
    yaw = np.radians(yaw_deg)

    rx = np.array([
        [1, 0, 0],
        [0, np.cos(roll), -np.sin(roll)],
        [0, np.sin(roll), np.cos(roll)],
    ])
    ry = np.array([
        [np.cos(pitch), 0, np.sin(pitch)],
        [0, 1, 0],
        [-np.sin(pitch), 0, np.cos(pitch)],
    ])
    rz = np.array([
        [np.cos(yaw), -np.sin(yaw), 0],
        [np.sin(yaw), np.cos(yaw), 0],
        [0, 0, 1],
    ])
    return rz @ ry @ rx


def rotation_matrix_to_euler_zyx(rotation_matrix):
    """Convert a rotation matrix to roll/pitch/yaw in ZYX convention."""
    sy = np.sqrt(rotation_matrix[0, 0] ** 2 + rotation_matrix[1, 0] ** 2)
    roll = np.degrees(np.arctan2(rotation_matrix[2, 1], rotation_matrix[2, 2]))
    pitch = np.degrees(np.arctan2(-rotation_matrix[2, 0], sy))
    yaw = np.degrees(np.arctan2(rotation_matrix[1, 0], rotation_matrix[0, 0]))
    return roll, pitch, yaw


def quaternion_to_euler_zyx(quaternion_xyzw):
    """Convert an XYZW quaternion to roll/pitch/yaw in degrees."""
    quaternion_xyzw = np.asarray(quaternion_xyzw, dtype=float)
    norm = np.linalg.norm(quaternion_xyzw)
    if norm < 1e-9:
        quaternion_xyzw = np.array([0.0, 0.0, 0.0, 1.0])
    else:
        quaternion_xyzw = quaternion_xyzw / norm

    rotation = SciRot.from_quat(quaternion_xyzw)
    yaw, pitch, roll = rotation.as_euler('zyx', degrees=True)
    return roll, pitch, yaw


def transform_matrix(rotation_matrix, translation_mm):
    transform = np.eye(4, dtype=float)
    transform[:3, :3] = rotation_matrix
    transform[:3, 3] = translation_mm.reshape(3)
    return transform


def optitrack_transform(position_mm, quaternion_xyzw):
    quat = np.asarray(quaternion_xyzw, dtype=float)
    norm = np.linalg.norm(quat)
    if norm < 1e-9:
        rotation = np.eye(3, dtype=float)
    else:
        rotation = SciRot.from_quat(quat / norm).as_matrix()
    return transform_matrix(rotation, np.asarray(position_mm, dtype=float))


def average_quaternion(quaternions):
    valid = []
    for quat in quaternions:
        quat = np.asarray(quat, dtype=float)
        norm = np.linalg.norm(quat)
        if norm > 1e-9 and np.all(np.isfinite(quat)):
            valid.append(quat / norm)
    if not valid:
        return np.array([0.0, 0.0, 0.0, 1.0], dtype=float)

    reference = valid[0]
    aligned = []
    for quat in valid:
        if float(np.dot(reference, quat)) < 0.0:
            quat = -quat
        aligned.append(quat)
    mean_quat = np.mean(np.vstack(aligned), axis=0)
    norm = np.linalg.norm(mean_quat)
    if norm < 1e-9:
        return np.array([0.0, 0.0, 0.0, 1.0], dtype=float)
    return mean_quat / norm


def rotation_matrix_from_axis_angle(axis_name, angle_deg):
    angle_rad = np.radians(angle_deg)
    cos_a = np.cos(angle_rad)
    sin_a = np.sin(angle_rad)
    if axis_name == "x":
        return np.array(
            [[1.0, 0.0, 0.0], [0.0, cos_a, -sin_a], [0.0, sin_a, cos_a]],
            dtype=float,
        )
    if axis_name == "y":
        return np.array(
            [[cos_a, 0.0, sin_a], [0.0, 1.0, 0.0], [-sin_a, 0.0, cos_a]],
            dtype=float,
        )
    if axis_name == "z":
        return np.array(
            [[cos_a, -sin_a, 0.0], [sin_a, cos_a, 0.0], [0.0, 0.0, 1.0]],
            dtype=float,
        )
    raise ValueError(f"Unsupported marker tilt axis: {axis_name}")


def estimate_camera_to_drone_transform(preliminary_results):
    rotations = []
    translations = []
    for result in preliminary_results:
        camera_transform = result.get('vision_camera_transform')
        drone_transform = result.get('optitrack_drone_transform')
        if camera_transform is None or drone_transform is None:
            continue
        if not np.isfinite(camera_transform).all() or not np.isfinite(drone_transform).all():
            continue

        camera_to_drone = np.linalg.inv(camera_transform) @ drone_transform
        rotations.append(SciRot.from_matrix(camera_to_drone[:3, :3]).as_quat())
        translations.append(camera_to_drone[:3, 3])

    if not rotations:
        return np.eye(4, dtype=float), {
            "enabled": False,
            "rows": 0,
            "translation_mm": [0.0, 0.0, 0.0],
            "quaternion_xyzw": [0.0, 0.0, 0.0, 1.0],
        }

    quat = average_quaternion(rotations)
    translation = np.nanmedian(np.vstack(translations), axis=0)
    rotation = SciRot.from_quat(quat).as_matrix()
    return transform_matrix(rotation, translation), {
        "enabled": True,
        "rows": len(rotations),
        "translation_mm": [float(value) for value in translation],
        "quaternion_xyzw": [float(value) for value in quat],
        "rotation_matrix": rotation.tolist(),
    }


def find_temporal_offset(vision_poses, optitrack_times, optitrack_drone_pos, max_offset_s=10.0, fps_ot=240.0):
    """
    Find temporal offset between vision and OptiTrack using cross-correlation.
    
    Args:
        vision_poses: List of dicts with 'time' and 'camera_pos' 
        optitrack_times: Time array for OptiTrack data (in seconds)
        optitrack_drone_pos: Position array for OptiTrack drone [N, 3]
        max_offset_s: Maximum offset to search in seconds
        fps_ot: OptiTrack sample rate (typically 240 Hz)
    
    Returns:
        Time offset in seconds (add this to vision_time to align to OptiTrack)
    """
    print("Finding temporal offset via cross-correlation...")
    
    # Extract vision Z data with times
    vision_times = []
    vision_z_vals = []
    for pose in vision_poses:
        if pose['camera_pos'] is not None and not np.isnan(pose['camera_pos'][2]):
            vision_times.append(pose['time'])
            vision_z_vals.append(pose['camera_pos'][2])
    
    if len(vision_z_vals) < 10:
        print("  ⚠ Not enough vision detections, skipping offset detection")
        return 0.0
    
    vision_times = np.array(vision_times)
    vision_z_vals = np.array(vision_z_vals)
    
    # Use OptiTrack drone Z position
    optitrack_z_vals = optitrack_drone_pos[:, 2]
    
    # Find common time window
    t_start = max(vision_times.min(), optitrack_times.min())
    t_end = min(vision_times.max(), optitrack_times.max())
    
    # Create uniform grid at OptiTrack sample rate
    dt = 1.0 / fps_ot
    t_grid = np.arange(t_start, t_end, dt)
    
    if len(t_grid) < 100:
        print("  ⚠ Time window too short for offset detection")
        return 0.0
    
    # Interpolate both to common grid
    f_vision = interp1d(vision_times, vision_z_vals, bounds_error=False, fill_value=np.nan)
    f_ot = interp1d(optitrack_times, optitrack_z_vals, bounds_error=False, fill_value=np.nan)
    
    vision_grid = f_vision(t_grid)
    ot_grid = f_ot(t_grid)
    
    # Find valid samples
    valid = np.isfinite(vision_grid) & np.isfinite(ot_grid)
    if valid.sum() < 100:
        print("  ⚠ Not enough valid samples for correlation")
        return 0.0
    
    # Normalize
    def normalize(x):
        x = x - np.nanmean(x)
        s = np.nanstd(x)
        return x / s if s > 0 else x
    
    vision_norm = normalize(np.where(valid, vision_grid, 0.0))
    ot_norm = normalize(np.where(valid, ot_grid, 0.0))
    
    # Cross-correlate
    xcorr = correlate(ot_norm, vision_norm, mode='full')
    lags = np.arange(-(len(vision_norm) - 1), len(ot_norm)) * dt
    
    # Find best lag within search range
    mask = np.abs(lags) <= max_offset_s
    if mask.sum() == 0:
        return 0.0
    
    best_lag = lags[mask][np.argmax(xcorr[mask])]
    print(f"  ✓ Offset found: {best_lag:+.3f} seconds (OptiTrack ahead)")
    
    return float(best_lag)


def nearest_optitrack_index(time_s, optitrack_times):
    idx = int(np.searchsorted(optitrack_times, time_s))
    if idx <= 0:
        return 0
    if idx >= len(optitrack_times):
        return len(optitrack_times) - 1
    before = idx - 1
    after = idx
    return before if abs(optitrack_times[before] - time_s) <= abs(optitrack_times[after] - time_s) else after


def load_optitrack_data(optitrack_csv):
    """Load OptiTrack data and extract drone and marker positions."""
    df = pd.read_csv(optitrack_csv, skiprows=7)
    
    print(f"OptiTrack data loaded: {len(df)} frames")
    print(f"Columns: {df.columns.tolist()[:20]}...")
    print()
    
    # fullTest rigid-body mapping:
    # RB1 = consta3 (constellation 3)
    # RB2 = consta2 (constellation 2)
    # RB3 = tellodrone (drone body)
    #
    # In this CSV layout the groups are:
    # RB1 quat: X, Y, Z, W       RB1 pos: X.1, Y.1, Z.1
    # RB2 quat: X.6, Y.6, Z.6, W.1  RB2 pos: X.7, Y.7, Z.7
    # RB3 quat: X.12, Y.12, Z.12, W.2  RB3 pos: X.13, Y.13, Z.13
    drone_pos = df[['X.13', 'Y.13', 'Z.13']].values
    drone_quat = df[['X.12', 'Y.12', 'Z.12', 'W.2']].values
    marker_configs = {
        2: df[['X.7', 'Y.7', 'Z.7']].values,   # consta2
        3: df[['X.1', 'Y.1', 'Z.1']].values,   # consta3
    }
    
    time_col = df['Time (Seconds)'].values if 'Time (Seconds)' in df.columns else np.arange(len(df)) / 240.0
    
    return {
        'time': time_col,
        'drone': drone_pos,
        'drone_quaternion': drone_quat,
        'markers': marker_configs,
        'frame_numbers': df['Frame'].values if 'Frame' in df.columns else np.arange(len(df)),
    }


def load_filtered_poses(poses_csv):
    """Load temporal filtered poses from CSV."""
    df = pd.read_csv(poses_csv)
    
    print(f"Filtered poses loaded: {len(df)} frames")
    print()
    
    results = []
    valid_pose_count = 0
    for idx, row in df.iterrows():
        use_gaussian = 'gauss_x' in row and row['gauss_x'] not in ('', None) and pd.notna(row['gauss_x'])
        x_key = 'gauss_x' if use_gaussian else 'filt_x'
        y_key = 'gauss_y' if use_gaussian else 'filt_y'
        z_key = 'gauss_z' if use_gaussian else 'filt_z'

        frame_val = int(row['frame']) if 'frame' in row and pd.notna(row['frame']) else int(idx)
        time_val = float(row['time_seconds']) if 'time_seconds' in row and pd.notna(row['time_seconds']) else float(idx) / 30.0

        config_val = None
        if 'config_id' in row and pd.notna(row['config_id']) and row['config_id'] != '':
            try:
                config_val = int(row['config_id'])
            except (ValueError, TypeError):
                config_val = None

        camera_pos = None
        if row.get('filter_status', '') == 'accepted' and row[x_key] not in ('', None) and row[y_key] not in ('', None) and row[z_key] not in ('', None):
            try:
                camera_pos = np.array([
                    float(row[x_key]),
                    float(row[y_key]),
                    float(row[z_key]),
                ])
                valid_pose_count += 1
            except (ValueError, TypeError):
                camera_pos = None

        roll = None
        pitch = None
        yaw = None
        if 'roll_deg' in row and pd.notna(row['roll_deg']) and row['roll_deg'] != '':
            try:
                roll = float(row['roll_deg'])
            except (ValueError, TypeError):
                roll = None
        if 'pitch_deg' in row and pd.notna(row['pitch_deg']) and row['pitch_deg'] != '':
            try:
                pitch = float(row['pitch_deg'])
            except (ValueError, TypeError):
                pitch = None
        if 'yaw_deg' in row and pd.notna(row['yaw_deg']) and row['yaw_deg'] != '':
            try:
                yaw = float(row['yaw_deg'])
            except (ValueError, TypeError):
                yaw = None

        reproj_err = None
        if 'reproj_err_px' in row and pd.notna(row['reproj_err_px']) and row['reproj_err_px'] != '':
            try:
                reproj_err = float(row['reproj_err_px'])
            except (ValueError, TypeError):
                reproj_err = None

        results.append({
            'frame': frame_val,
            'time': time_val,
            'config_id': config_val,
            'camera_pos': camera_pos,
            'camera_rpy_deg': np.array([roll, pitch, yaw], dtype=float) if roll is not None and pitch is not None and yaw is not None else None,
            'reproj_err': reproj_err,
            'position_source': 'gaussian' if use_gaussian else 'temporal',
            'has_vision_pose': camera_pos is not None,
        })
    
    print(f"Total timeline rows: {len(results)} frames")
    print(f"Valid filtered poses: {valid_pose_count} frames")
    if results:
        gaussian_count = sum(1 for r in results if r.get('position_source') == 'gaussian' and r.get('has_vision_pose'))
        temporal_count = sum(1 for r in results if r.get('position_source') == 'temporal' and r.get('has_vision_pose'))
        print(f"Position source: {gaussian_count} gaussian, {temporal_count} temporal")
    print()
    
    return results


def find_best_marker_match(camera_rel_pos, marker_positions, world_drone_pos):
    """
    Find which marker rigid body best explains the camera position.
    
    Logic: If camera is at position C relative to markers M, then in world frame:
    camera_world = marker_world + camera_rel
    
    We should have: camera_world ≈ drone_world (since camera is on drone)
    So: marker_world + camera_rel ≈ drone_world
    Therefore: camera_rel ≈ drone_world - marker_world
    """
    # Try each marker configuration to see which one is closest to drone
    best_config = None
    best_distance = float('inf')
    
    for config_id, marker_pos in marker_positions.items():
        # Expected camera position if this marker config is correct
        expected_camera = marker_pos + camera_rel_pos
        
        # Distance to actual drone position
        distance = np.linalg.norm(expected_camera - world_drone_pos)
        
        if distance < best_distance:
            best_distance = distance
            best_config = config_id
            best_world_pos = expected_camera
    
    return best_config, best_world_pos, best_distance


def template_to_optitrack_rotation(config_id):
    """Return local template-axis mapping for a detected Tello constellation."""
    return TELLO_TEMPLATE_TO_OPTITRACK_ROTATIONS.get(config_id, np.eye(3, dtype=float))


def pose_world_rotation(pose):
    """Convert the PnP template/camera rotation using the phone-style convention."""
    camera_rpy = pose.get('camera_rpy_deg')
    if camera_rpy is None or not np.all(np.isfinite(camera_rpy)):
        return np.eye(3, dtype=float)

    camera_rotation = euler_zyx_to_rotation_matrix(
        camera_rpy[0],
        camera_rpy[1],
        camera_rpy[2],
    )
    frame_map = np.array([
        [0, 0, -1],
        [0, 1, 0],
        [1, 0, 0],
    ], dtype=float)
    return template_to_optitrack_rotation(pose.get('config_id')) @ frame_map @ camera_rotation @ frame_map.T


def estimate_drone_from_calibrated_config(marker_world_pos, pose):
    """Apply the config-specific calibrated template/camera -> Tello transform."""
    config_id = pose.get('config_id')
    camera_rel_pos = pose.get('camera_pos')
    calibrated = TELLO_CONFIG_TO_DRONE_RELATIVE_TRANSFORMS.get(config_id)
    if calibrated is None or camera_rel_pos is None:
        return None, None, None, None

    rotation = calibrated["rotation"]
    translation = calibrated["translation"]
    drone_rel_pos = rotation @ camera_rel_pos + translation
    drone_world_pos = marker_world_pos + drone_rel_pos

    drone_world_rot = rotation @ pose_world_rotation(pose)
    orientation_correction = TELLO_CONFIG_ORIENTATION_CORRECTIONS.get(config_id)
    if orientation_correction is not None:
        drone_world_rot = orientation_correction @ drone_world_rot
    drone_quat = SciRot.from_matrix(drone_world_rot).as_quat()
    drone_roll, drone_pitch, drone_yaw = rotation_matrix_to_euler_zyx(drone_world_rot)
    return drone_world_pos, drone_rel_pos, (drone_roll, drone_pitch, drone_yaw), drone_quat


def convert_to_world_frame(
    filtered_poses,
    optitrack_data,
    video_fps=30.0,
    marker_tilt_deg=-15.0,
    marker_tilt_axis="x",
):
    """
    Convert camera-relative poses to world frame using OptiTrack marker positions.
    Automatically detects and corrects for temporal offset between OptiTrack and vision.
    """
    results = []
    
    ot_times = optitrack_data['time']
    ot_drone = optitrack_data['drone']
    ot_drone_quat = optitrack_data['drone_quaternion']
    ot_markers = optitrack_data['markers']
    
    # Find temporal offset
    offset_s = find_temporal_offset(filtered_poses, ot_times, ot_drone, max_offset_s=10.0, fps_ot=240.0)

    print("Converting poses to world frame...")
    print("-" * 80)
    print("Using phone-style config-specific constellation -> tellodrone transform")
    print("Marker tilt args are kept for old CLI compatibility but are not applied in this mode")
    if offset_s != 0:
        print(f"Applying temporal offset: {offset_s:+.3f} seconds")
        print()

    for pose in filtered_poses:
        frame_num = pose['frame']
        vision_time = pose['time']
        camera_rel_pos = pose['camera_pos']
        config_id = pose['config_id']
        
        # Apply offset: OptiTrack time = vision time + offset
        optitrack_time = vision_time + offset_s
        
        # Find nearest OptiTrack frame by recorded time.
        ot_frame_idx = nearest_optitrack_index(optitrack_time, ot_times)
        
        if ot_frame_idx >= len(ot_times) or ot_frame_idx < 0:
            # Frame outside OptiTrack range
            results.append({
                'frame': frame_num,
                'time': vision_time,
                'vision_camera_world': np.array([np.nan, np.nan, np.nan], dtype=float),
                'vision_drone_world': np.array([np.nan, np.nan, np.nan], dtype=float),
                'optitrack_drone': np.array([np.nan, np.nan, np.nan], dtype=float),
                'vision_world_quaternion': None,
                'vision_world_rpy': (None, None, None),
                'vision_camera_quaternion': None,
                'vision_camera_rpy': (None, None, None),
                'optitrack_drone_quaternion': None,
                'optitrack_drone_rpy': (None, None, None),
                'error_vector': np.array([np.nan, np.nan, np.nan], dtype=float),
                'error_distance': np.nan,
                'rotation_error_deg': np.nan,
                'config_id': config_id,
                'reproj_err': pose.get('reproj_err'),
            })
            continue
        
        # Get OptiTrack data for this time
        ot_drone_pos = ot_drone[ot_frame_idx]
        ot_drone_quaternion = ot_drone_quat[ot_frame_idx]
        ot_drone_roll, ot_drone_pitch, ot_drone_yaw = quaternion_to_euler_zyx(ot_drone_quaternion)
        
        # Get marker positions
        ot_marker_positions = {}
        for cfg, marker_data in ot_markers.items():
            if ot_frame_idx < len(marker_data):
                ot_marker_positions[cfg] = marker_data[ot_frame_idx]
        
        camera_world_pos = np.array([np.nan, np.nan, np.nan], dtype=float)
        drone_world_pos = np.array([np.nan, np.nan, np.nan], dtype=float)
        drone_rel_pos = np.array([np.nan, np.nan, np.nan], dtype=float)
        vision_world_quaternion = None
        vision_world_rpy = (None, None, None)
        rotation_error_deg = None

        if camera_rel_pos is not None:
            # Try to convert using the detected config.
            if config_id is not None and config_id in ot_marker_positions:
                marker_pos = ot_marker_positions[config_id]
                mapped_camera_rel_pos = template_to_optitrack_rotation(config_id) @ camera_rel_pos
                camera_world_pos = marker_pos + mapped_camera_rel_pos
                estimated = estimate_drone_from_calibrated_config(marker_pos, pose)
                if estimated[0] is not None:
                    drone_world_pos, drone_rel_pos, vision_world_rpy, vision_world_quaternion = estimated
            elif ot_marker_positions:
                # Fallback: try all markers and pick best match.
                best_config, camera_world_pos, _ = find_best_marker_match(
                    camera_rel_pos, ot_marker_positions, ot_drone_pos
                )
                if best_config in ot_marker_positions:
                    marker_pos = ot_marker_positions[best_config]
                    estimated = estimate_drone_from_calibrated_config(
                        marker_pos,
                        {**pose, 'config_id': best_config},
                    )
                    if estimated[0] is not None:
                        drone_world_pos, drone_rel_pos, vision_world_rpy, vision_world_quaternion = estimated

        if vision_world_quaternion is not None and np.all(np.isfinite(drone_world_pos)):
            optitrack_world_rotation = SciRot.from_quat(
                ot_drone_quaternion / (np.linalg.norm(ot_drone_quaternion) + 1e-9)
            )
            vision_world_rotation = SciRot.from_quat(vision_world_quaternion)
            relative_rotation = vision_world_rotation.inv() * optitrack_world_rotation
            rotation_error_deg = np.degrees(relative_rotation.magnitude())
        
        # Compute error
        error = drone_world_pos - ot_drone_pos
        if np.any(np.isnan(drone_world_pos)):
            error = np.array([np.nan, np.nan, np.nan], dtype=float)
            error_distance = np.nan
        else:
            error_distance = np.linalg.norm(error)

        results.append({
            'frame': frame_num,
            'time': vision_time,
            'vision_camera_world': camera_world_pos,
            'vision_drone_world': drone_world_pos,
            'optitrack_drone': ot_drone_pos,
            'vision_world_quaternion': vision_world_quaternion,
            'vision_world_rpy': vision_world_rpy,
            'vision_camera_quaternion': None,
            'vision_camera_rpy': (None, None, None),
            'optitrack_drone_quaternion': ot_drone_quaternion,
            'optitrack_drone_rpy': (ot_drone_roll, ot_drone_pitch, ot_drone_yaw),
            'error_vector': error,
            'error_distance': error_distance,
            'rotation_error_deg': rotation_error_deg,
            'config_id': config_id,
            'drone_rel_pos': drone_rel_pos,
            'reproj_err': pose.get('reproj_err'),
        })
    
    print(f"Converted {len(results)} poses to world frame")
    print()
    
    return results


def analyze_and_plot(conversion_results):
    """Analyze conversion results and create plots."""
    if not conversion_results:
        print("No conversion results to plot")
        return
    
    print("Analyzing world frame conversion results...")
    print("-" * 80)
    
    # Extract data
    times = np.array([r['time'] for r in conversion_results])
    vision_pos = np.array([r.get('vision_drone_world', r['vision_camera_world']) for r in conversion_results])
    optitrack_pos = np.array([r['optitrack_drone'] for r in conversion_results])
    errors = np.array([r['error_distance'] for r in conversion_results])
    rotation_errors = np.array([r['rotation_error_deg'] for r in conversion_results], dtype=float)
    
    valid_err = np.isfinite(errors)
    if not np.any(valid_err):
        print("No valid vision pose samples after conversion")
        return None, None

    # Compute statistics on valid (non-NaN) error samples only.
    mean_error = np.nanmean(errors)
    std_error = np.nanstd(errors)
    max_error = np.nanmax(errors)
    median_error = np.nanmedian(errors)
    
    print(f"Position Tracking Error Statistics:")
    print(f"  Mean:   {mean_error:7.1f} mm")
    print(f"  Std:    {std_error:7.1f} mm")
    print(f"  Median: {median_error:7.1f} mm")
    print(f"  Max:    {max_error:7.1f} mm")
    print()
    
    # Analyze per-axis error
    error_vectors = np.array([r['error_vector'] for r in conversion_results])
    print(f"Per-axis Error Statistics:")
    print(f"  X: mean={np.nanmean(error_vectors[:, 0]):+7.1f}mm, std={np.nanstd(error_vectors[:, 0]):7.1f}mm")
    print(f"  Y: mean={np.nanmean(error_vectors[:, 1]):+7.1f}mm, std={np.nanstd(error_vectors[:, 1]):7.1f}mm")
    print(f"  Z: mean={np.nanmean(error_vectors[:, 2]):+7.1f}mm, std={np.nanstd(error_vectors[:, 2]):7.1f}mm")
    print()

    valid_rot = np.isfinite(rotation_errors)
    if np.any(valid_rot):
        rot_valid = rotation_errors[valid_rot]
        print(f"Rotation Error Statistics (Projected vision drone vs OptiTrack quaternion):")
        print(f"  Mean:   {rot_valid.mean():7.2f} deg")
        print(f"  Std:    {rot_valid.std():7.2f} deg")
        print(f"  Median: {np.median(rot_valid):7.2f} deg")
        print(f"  Max:    {rot_valid.max():7.2f} deg")
        print()
    
    # Create plots (individual XYZ axis comparison, no plane plot)
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('Projected Vision Drone vs OptiTrack Position Comparison (World Frame)', fontsize=14, fontweight='bold')
    
    # Plot 1: X position over time
    ax = axes[0, 0]
    ax.plot(times, vision_pos[:, 0], 'b-', label='Vision X', alpha=0.7, linewidth=1.2)
    ax.plot(times, optitrack_pos[:, 0], 'r--', label='OptiTrack X', alpha=0.7, linewidth=1.2)
    ax.set_xlabel('Time (s)')
    ax.set_ylabel('X (mm)')
    ax.set_title('X Axis Comparison')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Plot 2: Y position over time
    ax = axes[0, 1]
    ax.plot(times, vision_pos[:, 1], 'g-', label='Vision Y', alpha=0.7, linewidth=1.2)
    ax.plot(times, optitrack_pos[:, 1], 'orange', linestyle='--', label='OptiTrack Y', alpha=0.7, linewidth=1.2)
    ax.set_xlabel('Time (s)')
    ax.set_ylabel('Y (mm)')
    ax.set_title('Y Axis Comparison')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Plot 3: Z position over time
    ax = axes[1, 0]
    ax.plot(times, vision_pos[:, 2], 'purple', label='Vision Z', alpha=0.7, linewidth=1.2)
    ax.plot(times, optitrack_pos[:, 2], 'brown', linestyle='--', label='OptiTrack Z', alpha=0.7, linewidth=1.2)
    ax.set_xlabel('Time (s)')
    ax.set_ylabel('Z (mm)')
    ax.set_title('Z Axis Comparison')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Plot 5/6: World-frame roll, pitch, yaw if available
    if np.any(valid_rot):
        fig_rot, rot_axes = plt.subplots(3, 2, figsize=(15, 11))
        fig_rot.suptitle('Projected Vision Drone vs OptiTrack Orientation Comparison (World Frame)', fontsize=14, fontweight='bold')

        vision_rpy = np.array([r['vision_world_rpy'] for r in conversion_results], dtype=float)
        optitrack_rpy = np.array([r['optitrack_drone_rpy'] for r in conversion_results], dtype=float)

        axis_specs = [
            ('Roll (deg)', 0),
            ('Pitch (deg)', 1),
            ('Yaw (deg)', 2),
        ]

        for row_idx, (label, idx) in enumerate(axis_specs):
            ax_l = rot_axes[row_idx, 0]
            ax_r = rot_axes[row_idx, 1]

            vis_vals = vision_rpy[:, idx]
            ot_vals = optitrack_rpy[:, idx]
            valid = np.isfinite(vis_vals) & np.isfinite(ot_vals)

            ax_l.plot(times[valid], vis_vals[valid], 'b-', label='Vision world', alpha=0.7, linewidth=1.2)
            ax_l.plot(times[valid], ot_vals[valid], 'r-', label='OptiTrack', alpha=0.7, linewidth=1.2)
            ax_l.set_xlabel('Time (s)')
            ax_l.set_title(f'{label} Over Time')
            ax_l.set_ylabel(label)
            ax_l.grid(True, alpha=0.3)
            ax_l.legend(loc='best', fontsize=8)

            angle_error = ((vis_vals - ot_vals + 180) % 360) - 180
            ax_r.plot(times[valid], angle_error[valid], 'g-', alpha=0.8, linewidth=1.2)
            ax_r.axhline(0, color='k', linestyle='--', linewidth=0.8, alpha=0.5)
            ax_r.set_xlabel('Time (s)')
            ax_r.set_title(f'{label} Error vs OptiTrack')
            ax_r.set_ylabel('Error (deg)')
            ax_r.grid(True, alpha=0.3)
        plt.tight_layout(rect=[0, 0, 1, 0.97])
    else:
        fig_rot = None
    
    # Plot 4: Error distance over time + reference lines
    ax = axes[1, 1]
    ax.plot(times, errors, 'k.-', markersize=3, alpha=0.7, label='3D position error')
    ax.axhline(mean_error, color='r', linestyle='--', linewidth=1.5, label=f'Mean: {mean_error:.1f}mm')
    ax.axhline(mean_error + std_error, color='orange', linestyle=':', linewidth=1.2, label=f'±1σ: {std_error:.1f}mm')
    ax.axhline(mean_error - std_error, color='orange', linestyle=':', linewidth=1.2)
    ax.set_xlabel('Time (s)')
    ax.set_ylabel('Error Distance (mm)')
    ax.set_title('3D Error vs Time')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    return fig, fig_rot


def main(poses_csv, optitrack_csv, output_dir, plot_path, marker_tilt_deg=-15.0, marker_tilt_axis="x"):
    """Main conversion and comparison workflow."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print("="*80)
    print("VISION TO WORLD FRAME CONVERSION + OPTITRACK COMPARISON")
    print("="*80)
    print()
    
    # Load data
    print("[Step 1] Loading data...")
    print("-" * 80)
    filtered_poses = load_filtered_poses(poses_csv)
    optitrack_data = load_optitrack_data(optitrack_csv)
    print()
    
    # Convert to world frame
    print("[Step 2] Converting camera-relative poses to world frame...")
    print("-" * 80)
    conversion_results = convert_to_world_frame(
        filtered_poses,
        optitrack_data,
        marker_tilt_deg=marker_tilt_deg,
        marker_tilt_axis=marker_tilt_axis,
    )
    print()
    
    # Save results
    print("[Step 3] Saving results...")
    print("-" * 80)
    output_csv = output_dir / 'world_frame_comparison.csv'
    with open(output_csv, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=[
            'frame', 'time', 
            'vision_x', 'vision_y', 'vision_z',
            'vision_camera_x', 'vision_camera_y', 'vision_camera_z',
            'optitrack_x', 'optitrack_y', 'optitrack_z',
            'vision_roll_world', 'vision_pitch_world', 'vision_yaw_world',
            'optitrack_roll', 'optitrack_pitch', 'optitrack_yaw',
            'error_x', 'error_y', 'error_z', 'error_distance',
            'rotation_error_deg',
            'vision_quat_x', 'vision_quat_y', 'vision_quat_z', 'vision_quat_w',
            'optitrack_quat_x', 'optitrack_quat_y', 'optitrack_quat_z', 'optitrack_quat_w'
        ])
        writer.writeheader()
        for r in conversion_results:
            vision_quat = r.get('vision_world_quaternion')
            if vision_quat is None or (isinstance(vision_quat, np.ndarray) and any(v is None for v in vision_quat)):
                vision_quat = [None, None, None, None]
            
            ot_quat = r.get('optitrack_drone_quaternion')
            if ot_quat is None or (isinstance(ot_quat, np.ndarray) and any(v is None for v in ot_quat)):
                ot_quat = [None, None, None, None]
            
            vision_rpy = r.get('vision_world_rpy')
            if vision_rpy is None or any(v is None for v in vision_rpy):
                vision_rpy = (None, None, None)
            
            ot_rpy = r.get('optitrack_drone_rpy')
            if ot_rpy is None or any(v is None for v in ot_rpy):
                ot_rpy = (None, None, None)
                
            vision_roll, vision_pitch, vision_yaw = vision_rpy
            ot_roll, ot_pitch, ot_yaw = ot_rpy
            vision_drone_world = r.get('vision_drone_world')
            if vision_drone_world is None:
                vision_drone_world = [np.nan, np.nan, np.nan]
            vision_camera_world = r.get('vision_camera_world')
            if vision_camera_world is None:
                vision_camera_world = [np.nan, np.nan, np.nan]
            ot_drone = r.get('optitrack_drone')
            if ot_drone is None:
                ot_drone = [np.nan, np.nan, np.nan]
            error_vec = r.get('error_vector')
            if error_vec is None:
                error_vec = [np.nan, np.nan, np.nan]
            writer.writerow({
                'frame': r.get('frame', ''),
                'time': f"{r.get('time', np.nan):.4f}",
                'vision_x': f"{vision_drone_world[0]:.2f}" if np.isfinite(vision_drone_world[0]) else '',
                'vision_y': f"{vision_drone_world[1]:.2f}" if np.isfinite(vision_drone_world[1]) else '',
                'vision_z': f"{vision_drone_world[2]:.2f}" if np.isfinite(vision_drone_world[2]) else '',
                'vision_camera_x': f"{vision_camera_world[0]:.2f}" if np.isfinite(vision_camera_world[0]) else '',
                'vision_camera_y': f"{vision_camera_world[1]:.2f}" if np.isfinite(vision_camera_world[1]) else '',
                'vision_camera_z': f"{vision_camera_world[2]:.2f}" if np.isfinite(vision_camera_world[2]) else '',
                'optitrack_x': f"{ot_drone[0]:.2f}" if np.isfinite(ot_drone[0]) else '',
                'optitrack_y': f"{ot_drone[1]:.2f}" if np.isfinite(ot_drone[1]) else '',
                'optitrack_z': f"{ot_drone[2]:.2f}" if np.isfinite(ot_drone[2]) else '',
                'vision_roll_world': '' if vision_roll is None else f"{vision_roll:.2f}",
                'vision_pitch_world': '' if vision_pitch is None else f"{vision_pitch:.2f}",
                'vision_yaw_world': '' if vision_yaw is None else f"{vision_yaw:.2f}",
                'optitrack_roll': '' if ot_roll is None else f"{ot_roll:.2f}",
                'optitrack_pitch': '' if ot_pitch is None else f"{ot_pitch:.2f}",
                'optitrack_yaw': '' if ot_yaw is None else f"{ot_yaw:.2f}",
                'error_x': f"{error_vec[0]:.2f}" if np.isfinite(error_vec[0]) else '',
                'error_y': f"{error_vec[1]:.2f}" if np.isfinite(error_vec[1]) else '',
                'error_z': f"{error_vec[2]:.2f}" if np.isfinite(error_vec[2]) else '',
                'error_distance': f"{r.get('error_distance', np.nan):.2f}" if np.isfinite(r.get('error_distance', np.nan)) else '',
                'rotation_error_deg': '' if r.get('rotation_error_deg') is None else f"{r.get('rotation_error_deg'):.2f}",
                'vision_quat_x': '' if vision_quat[0] is None else f"{vision_quat[0]:.6f}",
                'vision_quat_y': '' if vision_quat[1] is None else f"{vision_quat[1]:.6f}",
                'vision_quat_z': '' if vision_quat[2] is None else f"{vision_quat[2]:.6f}",
                'vision_quat_w': '' if vision_quat[3] is None else f"{vision_quat[3]:.6f}",
                'optitrack_quat_x': f"{ot_quat[0]:.6f}" if ot_quat[0] is not None else '',
                'optitrack_quat_y': f"{ot_quat[1]:.6f}" if ot_quat[1] is not None else '',
                'optitrack_quat_z': f"{ot_quat[2]:.6f}" if ot_quat[2] is not None else '',
                'optitrack_quat_w': f"{ot_quat[3]:.6f}" if ot_quat[3] is not None else '',
            })
    print(f"✓ Saved comparison: {output_csv}")
    print()
    
    # Analyze and plot
    print("[Step 4] Analyzing and plotting results...")
    print("-" * 80)
    fig, fig_rot = analyze_and_plot(conversion_results)
    
    if fig:
        if plot_path is None:
            plot_path = output_dir / 'world_frame_comparison.png'
        fig.savefig(plot_path, dpi=150, bbox_inches='tight')
        print(f"✓ Saved plot: {plot_path}")
        plt.close(fig)
    
    if fig_rot is not None:
        rotation_plot_path = output_dir / 'world_frame_rotation_comparison.png'
        fig_rot.savefig(rotation_plot_path, dpi=150, bbox_inches='tight')
        print(f"✓ Saved rotation plot: {rotation_plot_path}")
        plt.close(fig_rot)
    print()
    
    print("="*80)
    print("COMPLETE")
    print("="*80)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Convert poses to world frame and compare with OptiTrack')
    parser.add_argument('--poses-csv', type=str, default='temporalfilter/poses_filtered.csv',
                       help='Filtered poses CSV (default: temporalfilter/poses_filtered.csv)')
    parser.add_argument('--optitrack-csv', type=str, default='tello_drone/fullTest/Tello_OT/3fold_23_001.csv',
                       help='OptiTrack CSV file')
    parser.add_argument('--output-dir', type=str, default='temporalfilter',
                       help='Output directory (default: temporalfilter)')
    parser.add_argument('--plot', type=str, default=None,
                       help='Output plot path')
    parser.add_argument('--marker-tilt-deg', type=float, default=-15.0,
                       help='Marker-local tilt correction in degrees (default: -15)')
    parser.add_argument('--marker-tilt-axis', choices=['x', 'y', 'z'], default='x',
                       help='Marker-local tilt axis (default: x)')
    
    args = parser.parse_args()
    
    main(
        poses_csv=args.poses_csv,
        optitrack_csv=args.optitrack_csv,
        output_dir=args.output_dir,
        plot_path=args.plot,
        marker_tilt_deg=args.marker_tilt_deg,
        marker_tilt_axis=args.marker_tilt_axis,
    )

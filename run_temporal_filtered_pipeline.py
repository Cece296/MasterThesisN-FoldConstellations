#!/usr/bin/env python3
"""
Full pipeline: constellation detection → temporal filtering → annotated video + CSV output
"""

import argparse
import csv
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d

# Add paths for imports
sys.path.insert(0, str(Path(__file__).parent / "master-thesis-drone-markers"))
sys.path.insert(0, str(Path(__file__).parent / "camera-calibration-with-large-chessboards"))

from detect_3fold_phase_based import detect_3fold_constellations
from detect_4fold_phase_based import detect_4fold_constellations
from detect_5fold_phase_based import detect_5fold_constellations
from src.temporal_pose_filter import TemporalPoseFilter


DETECTION_DEFAULTS = {
    "3fold": {
        "constellation_ids": (2, 3),
        "kernel_size": 15,
        "min_distance": 30,
        "threshold_relative": 0.4,
        "threshold_absolute": 30.0,
        "phase_tolerance": 7.0,
        "position_tolerance_mm": 15.0,
        "min_confidence": 0.6,
    },
    "4fold": {
        "constellation_ids": (2, 3),
        "kernel_size": 15,
        "min_distance": 30,
        "threshold_relative": 0.5,
        "threshold_absolute": 22.0,
        "phase_tolerance": 7.0,
        "position_tolerance_mm": 15.0,
        "min_confidence": 0.6,
    },
    "5fold": {
        "constellation_ids": (2, 3),
        "kernel_size": 15,
        "min_distance": 30,
        "threshold_relative": 0.5,
        "threshold_absolute": 7.0,
        "phase_tolerance": 7.0,
        "position_tolerance_mm": 15.0,
        "min_confidence": 0.6,
    },
}


def get_detector_for_fold(fold_type):
    detectors = {
        "3fold": detect_3fold_constellations,
        "4fold": detect_4fold_constellations,
        "5fold": detect_5fold_constellations,
    }
    if fold_type not in detectors:
        raise ValueError(f"Unsupported fold type: {fold_type}")
    return detectors[fold_type]


def get_detection_params_for_fold(
    fold_type,
    kernel_size=None,
    min_distance=None,
    threshold_relative=None,
    threshold_absolute=None,
    phase_tolerance=None,
    position_tolerance_mm=None,
    min_confidence=None,
):
    if fold_type not in DETECTION_DEFAULTS:
        raise ValueError(f"Unsupported fold type: {fold_type}")

    params = dict(DETECTION_DEFAULTS[fold_type])
    if kernel_size is not None:
        params["kernel_size"] = kernel_size
    if min_distance is not None:
        params["min_distance"] = min_distance
    if threshold_relative is not None:
        params["threshold_relative"] = threshold_relative
    if threshold_absolute is not None:
        params["threshold_absolute"] = threshold_absolute
    if phase_tolerance is not None:
        params["phase_tolerance"] = phase_tolerance
    if position_tolerance_mm is not None:
        params["position_tolerance_mm"] = position_tolerance_mm
    if min_confidence is not None:
        params["min_confidence"] = min_confidence

    return params


def gaussian_smooth_series(values, sigma):
    """Smooth a 1D series while preserving NaN gaps."""
    values = np.asarray(values, dtype=float)
    nan_mask = np.isnan(values)

    if np.all(nan_mask):
        return values

    valid_indices = np.where(~nan_mask)[0]
    if len(valid_indices) < 3:
        return values

    interpolated = np.interp(np.arange(len(values)), valid_indices, values[~nan_mask])
    smoothed = gaussian_filter1d(interpolated, sigma=sigma)
    smoothed[nan_mask] = np.nan
    return smoothed


def run_full_pipeline(
    video_path,
    output_csv_path,
    output_video_path,
    fold_type="3fold",
    threshold_mm=600,
    gaussian_sigma_x=1.5,
    gaussian_sigma_y=2.0,
    gaussian_sigma_z=2.0,
    det_kernel_size=None,
    det_min_distance=None,
    det_threshold_relative=None,
    det_threshold_absolute=None,
    det_phase_tolerance=None,
    det_position_tolerance_mm=None,
    det_min_confidence=None,
    max_frames=None,
    show_preview=False,
):
    """
    Run full constellation detection + temporal filtering pipeline.
    
    Process:
    1. Detect constellations and estimate poses
    2. Save raw detection log
    3. Apply temporal filtering
    4. Save filtered poses to CSV
    5. Create annotated video with constellation frames
    """
    
    video_path = Path(video_path)
    output_csv_path = Path(output_csv_path)
    output_video_path = Path(output_video_path)
    
    if not video_path.exists():
        raise FileNotFoundError(f"Video not found: {video_path}")
    
    output_csv_path.parent.mkdir(parents=True, exist_ok=True)
    output_video_path.parent.mkdir(parents=True, exist_ok=True)
    
    print("="*80)
    print("FULL PIPELINE: CONSTELLATION DETECTION + TEMPORAL FILTERING")
    print("="*80)
    print(f"Video: {video_path.name}")
    print(f"Fold type: {fold_type}")
    print(f"Output CSV: {output_csv_path}")
    print(f"Output Video: {output_video_path}")
    print(f"Temporal Filter Threshold: {threshold_mm}mm")
    print(f"Gaussian Smoothing: X={gaussian_sigma_x}, Y={gaussian_sigma_y}, Z={gaussian_sigma_z}")
    detection_params = get_detection_params_for_fold(
        fold_type=fold_type,
        kernel_size=det_kernel_size,
        min_distance=det_min_distance,
        threshold_relative=det_threshold_relative,
        threshold_absolute=det_threshold_absolute,
        phase_tolerance=det_phase_tolerance,
        position_tolerance_mm=det_position_tolerance_mm,
        min_confidence=det_min_confidence,
    )
    print(
        "Detection Params: "
        f"kernel={detection_params['kernel_size']}, "
        f"min_dist={detection_params['min_distance']}, "
        f"thr_rel={detection_params['threshold_relative']}, "
        f"thr_abs={detection_params['threshold_absolute']}, "
        f"phase_tol={detection_params['phase_tolerance']}, "
        f"pos_tol_mm={detection_params['position_tolerance_mm']}, "
        f"min_conf={detection_params['min_confidence']}, "
        f"constellations={detection_params['constellation_ids']}"
    )
    print()
    
    # ──────────────────────────────────────────────────────────────────────────────
    # Step 1: Run constellation detection with pose estimation
    # ──────────────────────────────────────────────────────────────────────────────
    print("[Step 1] Running constellation detection with pose estimation...")
    print("-" * 80)
    
    temp_log_path = output_csv_path.parent / ".detection_log_temp.csv"
    temp_video_path = output_csv_path.parent / ".detection_video_temp.mp4"
    
    detector = get_detector_for_fold(fold_type)
    stats = detector(
        video_path=video_path,
        output_video_path=str(temp_video_path),
        log_path=str(temp_log_path),
        constellation_ids=detection_params["constellation_ids"],
        kernel_size=detection_params["kernel_size"],
        min_distance=detection_params["min_distance"],
        threshold_relative=detection_params["threshold_relative"],
        threshold_absolute=detection_params["threshold_absolute"],
        phase_tolerance=detection_params["phase_tolerance"],
        position_tolerance_mm=detection_params["position_tolerance_mm"],
        min_confidence=detection_params["min_confidence"],
        estimate_pose=True,
        max_frames=max_frames,
        show_preview=show_preview,
    )
    
    print()
    print(f"Detection complete. Temporary log: {temp_log_path}")
    
    # ──────────────────────────────────────────────────────────────────────────────
    # Step 2: Load raw detection data and apply temporal filtering
    # ──────────────────────────────────────────────────────────────────────────────
    print()
    print("[Step 2] Loading and filtering detections...")
    print("-" * 80)
    
    temporal_filter = TemporalPoseFilter(threshold_mm=threshold_mm)
    
    raw_detections = []
    filtered_detections = []
    filtered_x_series = []
    filtered_y_series = []
    filtered_z_series = []
    
    with open(temp_log_path, 'r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            raw_detections.append(row)
            
            # Extract pose if available
            if row['x_mm'] and row['y_mm'] and row['z_mm']:
                try:
                    x = float(row['x_mm'])
                    y = float(row['y_mm'])
                    z = float(row['z_mm'])
                    
                    # Reconstruct pose dict in tvec format for TemporalPoseFilter
                    pose_dict = {
                        'tvec': np.array([[x], [y], [z]], dtype=np.float32)
                    }
                    
                    # Apply temporal filter (uses tvec internally)
                    filtered_pose, reason = temporal_filter.filter(pose_dict)
                    
                    # Record result
                    filtered_row = row.copy()
                    if filtered_pose is not None:
                        filtered_row['filter_status'] = 'accepted'
                        tvec_values = filtered_pose['tvec'].flatten()
                        filtered_row['filt_x'] = str(tvec_values[0])
                        filtered_row['filt_y'] = str(tvec_values[1])
                        filtered_row['filt_z'] = str(tvec_values[2])
                        filtered_x_series.append(float(tvec_values[0]))
                        filtered_y_series.append(float(tvec_values[1]))
                        filtered_z_series.append(float(tvec_values[2]))
                        filtered_detections.append(filtered_row)
                    else:
                        filtered_row['filter_status'] = f'rejected: {reason}'
                        filtered_row['filt_x'] = ''
                        filtered_row['filt_y'] = ''
                        filtered_row['filt_z'] = ''
                        filtered_x_series.append(np.nan)
                        filtered_y_series.append(np.nan)
                        filtered_z_series.append(np.nan)
                        filtered_detections.append(filtered_row)
                except (ValueError, TypeError):
                    # Invalid pose data
                    filtered_row = row.copy()
                    filtered_row['filter_status'] = 'invalid_pose'
                    filtered_row['filt_x'] = ''
                    filtered_row['filt_y'] = ''
                    filtered_row['filt_z'] = ''
                    filtered_x_series.append(np.nan)
                    filtered_y_series.append(np.nan)
                    filtered_z_series.append(np.nan)
                    filtered_detections.append(filtered_row)
            else:
                # No pose data
                filtered_row = row.copy()
                filtered_row['filter_status'] = 'no_detection'
                filtered_row['filt_x'] = ''
                filtered_row['filt_y'] = ''
                filtered_row['filt_z'] = ''
                filtered_x_series.append(np.nan)
                filtered_y_series.append(np.nan)
                filtered_z_series.append(np.nan)
                filtered_detections.append(filtered_row)
    
    print(f"Loaded {len(raw_detections)} detections from {temp_log_path}")
    print(f"Processed {len(filtered_detections)} frames through temporal filter")
    print()

    # Step 2b: Gaussian smoothing after temporal filtering
    print("[Step 2b] Applying Gaussian smoothing to temporal-filtered XYZ series...")
    print("-" * 80)
    gauss_x = gaussian_smooth_series(filtered_x_series, gaussian_sigma_x)
    gauss_y = gaussian_smooth_series(filtered_y_series, gaussian_sigma_y)
    gauss_z = gaussian_smooth_series(filtered_z_series, gaussian_sigma_z)

    for idx, row in enumerate(filtered_detections):
        row['gauss_x'] = '' if np.isnan(gauss_x[idx]) else str(gauss_x[idx])
        row['gauss_y'] = '' if np.isnan(gauss_y[idx]) else str(gauss_y[idx])
        row['gauss_z'] = '' if np.isnan(gauss_z[idx]) else str(gauss_z[idx])

    print(f"✓ Gaussian smoothing applied to {np.sum(~np.isnan(gauss_x))} X, {np.sum(~np.isnan(gauss_y))} Y, {np.sum(~np.isnan(gauss_z))} Z samples")
    print()
    
    # ──────────────────────────────────────────────────────────────────────────────
    # Step 3: Save filtered data to CSV
    # ──────────────────────────────────────────────────────────────────────────────
    print("[Step 3] Saving filtered poses to CSV...")
    print("-" * 80)
    
    fieldnames = list(filtered_detections[0].keys()) if filtered_detections else []
    if 'filter_status' not in fieldnames:
        fieldnames.append('filter_status')
    if 'filt_x' not in fieldnames:
        fieldnames.extend(['filt_x', 'filt_y', 'filt_z'])
    if 'gauss_x' not in fieldnames:
        fieldnames.extend(['gauss_x', 'gauss_y', 'gauss_z'])
    
    with open(output_csv_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(filtered_detections)
    
    print(f"✓ Saved filtered poses: {output_csv_path}")
    print()
    
    # ──────────────────────────────────────────────────────────────────────────────
    # Step 4: Create annotated video with enhanced constellation markers and labels
    # ──────────────────────────────────────────────────────────────────────────────
    print("[Step 4] Creating annotated video with constellation markers...")
    print("-" * 80)
    
    # Import detection modules for fast marker and constellation detection
    from src.detection import (
        compute_magnitude_and_phase_response,
        find_marker_peaks_with_phase,
        undistort_frame,
    )
    from MarkerLocator.MarkerTracker import MarkerTracker
    from tello_calibration import TelloCalibration
    
    # Use the same Tello calibration as the detector call above.
    camera_matrix = TelloCalibration.camera_matrix
    dist_coeffs = TelloCalibration.dist_coeffs
    
    # Get fold order from fold_type parameter
    fold_order = {"3fold": 3, "4fold": 4, "5fold": 5}.get(fold_type, 3)
    tracker = MarkerTracker(order=fold_order, kernel_size=detection_params.get('kernel_size', 15), scale_factor=1.0)
    
    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(str(output_video_path), fourcc, fps, (width, height))
    
    frame_idx = 0
    accepted_count = 0
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret or (max_frames and frame_idx >= max_frames):
            break
        
        # Get corresponding detection result
        if frame_idx < len(filtered_detections):
            detection = filtered_detections[frame_idx]
            status = detection.get('filter_status', 'unknown')
            
            # Convert frame number to time
            frame_time_s = frame_idx / fps
            time_mm_ss = f"{int(frame_time_s // 60):02d}:{int(frame_time_s % 60):02d}"
            
            # Draw frame info header
            cv2.putText(frame, f"Frame {frame_idx} | {time_mm_ss}", (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
            
            # Detect markers and constellation for visual annotation
            try:
                # Undistort only for marker detection, not for final output
                frame_undistorted = undistort_frame(frame, camera_matrix, dist_coeffs)
                grayscale = cv2.cvtColor(frame_undistorted, cv2.COLOR_BGR2GRAY)
                magnitude, phase = compute_magnitude_and_phase_response(grayscale, tracker)
                markers = find_marker_peaks_with_phase(
                    magnitude, phase,
                    min_distance=detection_params.get('min_distance', 30),
                    threshold_relative=detection_params.get('threshold_relative', 0.4),
                    threshold_absolute=detection_params.get('threshold_absolute', 30.0),
                )
                
                # Keep raw frame for video output, transform marker coords to raw frame
                # Map marker coordinates from undistorted back to raw frame
                if len(markers) > 0 and camera_matrix is not None and dist_coeffs is not None:
                    markers_undist_px = np.array([[x, y] for x, y, s, p in markers], dtype=np.float32)
                    markers_raw_px = cv2.undistortPoints(markers_undist_px.reshape(-1, 1, 2), 
                                                          camera_matrix, dist_coeffs, P=camera_matrix)
                    # Convert back to video coordinates
                    markers_raw = [(markers_raw_px[i, 0, 0], markers_raw_px[i, 0, 1], s, p) 
                                   for i, (_, _, s, p) in enumerate(markers)]
                    markers = markers_raw
                
                # Try to match constellation to get only the markers in this constellation
                constellation_markers = None
                constellation_center = None
                
                if len(markers) > 0 and status == 'accepted':
                    # Get the constellation ID from detection
                    config_id = detection.get('config_id')
                    if config_id and config_id != '' and config_id != 'None':
                        try:
                            config_id = int(config_id)
                            # Import constellation matching
                            from src.constellation_phase_based import identify_all_constellations_phase_based
                            
                            # Try to identify constellations
                            all_matches = identify_all_constellations_phase_based(
                                markers,
                                constellation_ids=detection_params["constellation_ids"],
                                phase_tolerance=detection_params.get('phase_tolerance', 7.0),
                                position_tolerance_mm=detection_params.get('position_tolerance_mm', 15.0),
                                min_confidence=detection_params.get('min_confidence', 0.6),
                                n_fold=fold_order,
                            )
                            
                            # Find the matching constellation
                            for match_info in all_matches:
                                if match_info['config_id'] == config_id:
                                    constellation_markers = match_info.get('matched_markers', [])
                                    break
                        except Exception as e:
                            # If constellation matching fails, use all markers as fallback
                            constellation_markers = markers
                    else:
                        constellation_markers = markers
                else:
                    constellation_markers = markers
                
                # Draw constellation markers as GREEN dots
                if constellation_markers:
                    for x, y, _, _ in constellation_markers:
                        cv2.circle(frame, (int(x), int(y)), 6, (0, 255, 0), -1)    # Green fill
                        cv2.circle(frame, (int(x), int(y)), 6, (0, 200, 0), 2)     # Green border
                    
                    # Calculate and draw constellation CENTER as YELLOW dot
                    marker_px = np.array([[x, y] for x, y, _, _ in constellation_markers])
                    center_x = np.mean(marker_px[:, 0])
                    center_y = np.mean(marker_px[:, 1])
                    cv2.circle(frame, (int(center_x), int(center_y)), 8, (0, 255, 255), -1)  # Yellow fill
                    cv2.circle(frame, (int(center_x), int(center_y)), 8, (0, 200, 200), 2)   # Yellow border
                
            except Exception as e:
                # If marker detection fails, continue without markers
                pass
            
            # Draw status info
            if status == 'accepted':
                color = (0, 255, 0)  # Green - accepted
                accepted_count += 1
                try:
                    x, y, z = float(detection['filt_x']), float(detection['filt_y']), float(detection['filt_z'])
                    config_id = detection.get('config_id', 'N/A')
                    
                    # Status line
                    cv2.putText(frame, "✓ ACCEPTED (Filtered)", (10, 65), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.75, color, 2)
                    
                    # Position info
                    cv2.putText(frame, f"Position: X={x:+7.1f}  Y={y:+7.1f}  Z={z:+7.1f} mm", (10, 100), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 1)
                    
                    # Constellation info
                    cv2.putText(frame, f"Constellation: {config_id}", (10, 125), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 1)
                    
                    # Reprojection error if available
                    reproj_err = detection.get('reproj_err_px')
                    if reproj_err and reproj_err != '':
                        cv2.putText(frame, f"Reproject Error: {float(reproj_err):.2f} px", (10, 150), 
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 1)
                    
                except (ValueError, TypeError):
                    color = (0, 255, 0)
                    cv2.putText(frame, "✓ ACCEPTED (Filtered)", (10, 65), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.75, color, 2)
                    
            elif 'rejected' in status:
                color = (0, 0, 255)  # Red - rejected
                reason = status.replace('rejected: ', '')
                cv2.putText(frame, f"✗ REJECTED", (10, 65), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.75, color, 2)
                cv2.putText(frame, f"Reason: {reason}", (10, 95), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 1)
                
            elif status == 'no_detection':
                color = (200, 200, 0)  # Cyan
                cv2.putText(frame, "○ NO DETECTION in this frame", (10, 65), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.75, color, 2)
                
            else:
                color = (200, 200, 0)  # Cyan - other status
                cv2.putText(frame, f"○ {status.upper()}", (10, 65), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.75, color, 2)
        
        out.write(frame)
        frame_idx += 1
    
    cap.release()
    out.release()
    
    print(f"✓ Created annotated video: {output_video_path}")
    print(f"  Total frames: {frame_idx}")
    print(f"  Accepted frames: {accepted_count} ({accepted_count/frame_idx*100:.1f}%)")
    print()
    
    # ──────────────────────────────────────────────────────────────────────────────
    # Step 5: Print statistics
    # ──────────────────────────────────────────────────────────────────────────────
    print("[Step 5] Statistics")
    print("-" * 80)
    
    # Count filter actions
    accepted = sum(1 for d in filtered_detections if d.get('filter_status') == 'accepted')
    rejected = sum(1 for d in filtered_detections if 'rejected' in d.get('filter_status', ''))
    no_detect = sum(1 for d in filtered_detections if d.get('filter_status') == 'no_detection')
    invalid = sum(1 for d in filtered_detections if d.get('filter_status') == 'invalid_pose')
    
    print(f"Filter Summary:")
    print(f"  Total frames: {len(filtered_detections)}")
    print(f"  Accepted: {accepted} ({accepted/len(filtered_detections)*100:.1f}%)")
    print(f"  Rejected: {rejected} ({rejected/len(filtered_detections)*100:.1f}%)")
    print(f"  No detection: {no_detect} ({no_detect/len(filtered_detections)*100:.1f}%)")
    print(f"  Invalid pose: {invalid} ({invalid/len(filtered_detections)*100:.1f}%)")
    print()
    
    print("="*80)
    print("PIPELINE COMPLETE")
    print("="*80)
    print(f"Output files:")
    print(f"  1. CSV: {output_csv_path}")
    print(f"  2. Video: {output_video_path}")
    print()
    
    # Clean up temp files
    if temp_log_path.exists():
        temp_log_path.unlink()
    if temp_video_path.exists():
        temp_video_path.unlink()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Full pipeline: constellation detection + temporal filtering')
    parser.add_argument('video', type=str, help='Input video path')
    parser.add_argument('--fold-type', choices=['3fold', '4fold', '5fold'], default='3fold', help='Marker fold type for constellation detection')
    parser.add_argument('--output-csv', '-c', type=str, default=None, help='Output CSV path (default: temporalfilter/poses.csv)')
    parser.add_argument('--output-video', '-v', type=str, default=None, help='Output video path (default: temporalfilter/annotated.mp4)')
    parser.add_argument('--threshold', '-t', type=float, default=600, help='Temporal filter threshold in mm (default: 600)')
    parser.add_argument('--gaussian-sigma-x', type=float, default=1.5, help='Gaussian smoothing sigma for X axis (default: 1.5)')
    parser.add_argument('--gaussian-sigma-y', type=float, default=2.0, help='Gaussian smoothing sigma for Y axis (default: 2.0)')
    parser.add_argument('--gaussian-sigma-z', type=float, default=2.0, help='Gaussian smoothing sigma for Z axis (default: 2.0)')
    parser.add_argument('--det-kernel-size', type=int, default=None, help='Detector kernel size override (default: fold-specific)')
    parser.add_argument('--det-min-distance', type=int, default=None, help='Detector min peak distance override (default: fold-specific)')
    parser.add_argument('--det-threshold-relative', type=float, default=None, help='Detector relative threshold override (default: fold-specific)')
    parser.add_argument('--det-threshold-absolute', type=float, default=None, help='Detector absolute threshold override (default: fold-specific)')
    parser.add_argument('--det-phase-tolerance', type=float, default=None, help='Detector phase tolerance override in degrees (default: fold-specific)')
    parser.add_argument('--det-position-tolerance-mm', type=float, default=None, help='Detector position tolerance override in mm (default: fold-specific)')
    parser.add_argument('--det-min-confidence', type=float, default=None, help='Detector min confidence override (default: fold-specific)')
    parser.add_argument('--max-frames', type=int, help='Maximum frames to process')
    parser.add_argument('--preview', action='store_true', help='Show live preview during detection')
    
    args = parser.parse_args()
    
    # Default output paths
    output_csv = args.output_csv or 'temporalfilter/poses_filtered.csv'
    output_video = args.output_video or 'temporalfilter/annotated_filtered.mp4'
    
    run_full_pipeline(
        video_path=args.video,
        output_csv_path=output_csv,
        output_video_path=output_video,
        fold_type=args.fold_type,
        threshold_mm=args.threshold,
        gaussian_sigma_x=args.gaussian_sigma_x,
        gaussian_sigma_y=args.gaussian_sigma_y,
        gaussian_sigma_z=args.gaussian_sigma_z,
        det_kernel_size=args.det_kernel_size,
        det_min_distance=args.det_min_distance,
        det_threshold_relative=args.det_threshold_relative,
        det_threshold_absolute=args.det_threshold_absolute,
        det_phase_tolerance=args.det_phase_tolerance,
        det_position_tolerance_mm=args.det_position_tolerance_mm,
        det_min_confidence=args.det_min_confidence,
        max_frames=args.max_frames,
        show_preview=args.preview,
    )

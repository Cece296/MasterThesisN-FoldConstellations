#!/usr/bin/env python3
"""Run marker detection, temporal filtering, and annotated video export."""

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d

from detect_nfold_phase_based import detect_nfold_constellations, params_for_fold
from MarkerLocator.MarkerTracker import MarkerTracker
from src.constellation_phase_based import identify_all_constellations_phase_based
from src.detection import (
    compute_magnitude_and_phase_response,
    find_marker_peaks_with_phase,
    undistort_frame,
)
from src.temporal_pose_filter import TemporalPoseFilter
from tello_calibration import TelloCalibration


FOLD_ORDER = {"3fold": 3, "4fold": 4, "5fold": 5}


def gaussian_smooth_series(values, sigma):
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


def status_row(row, status, x=np.nan, y=np.nan, z=np.nan):
    row = row.copy()
    row["filter_status"] = status
    row["filt_x"] = "" if np.isnan(x) else str(x)
    row["filt_y"] = "" if np.isnan(y) else str(y)
    row["filt_z"] = "" if np.isnan(z) else str(z)
    return row


def load_and_filter_detections(log_path, threshold_mm):
    temporal_filter = TemporalPoseFilter(threshold_mm=threshold_mm)
    rows = []
    filtered_xyz = []

    with open(log_path, newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            try:
                x = float(row["x_mm"])
                y = float(row["y_mm"])
                z = float(row["z_mm"])
            except (TypeError, ValueError):
                rows.append(status_row(row, "no_detection"))
                filtered_xyz.append((np.nan, np.nan, np.nan))
                continue

            pose = {"tvec": np.array([[x], [y], [z]], dtype=np.float32)}
            filtered_pose, reason = temporal_filter.filter(pose)

            if filtered_pose is None:
                rows.append(status_row(row, f"rejected: {reason}"))
                filtered_xyz.append((np.nan, np.nan, np.nan))
                continue

            fx, fy, fz = filtered_pose["tvec"].flatten()
            rows.append(status_row(row, "accepted", fx, fy, fz))
            filtered_xyz.append((float(fx), float(fy), float(fz)))

    return rows, np.asarray(filtered_xyz, dtype=float)


def add_gaussian_columns(rows, xyz, sigma_x, sigma_y, sigma_z):
    if len(rows) == 0:
        return rows

    smoothed = np.column_stack(
        [
            gaussian_smooth_series(xyz[:, 0], sigma_x),
            gaussian_smooth_series(xyz[:, 1], sigma_y),
            gaussian_smooth_series(xyz[:, 2], sigma_z),
        ]
    )

    for row, values in zip(rows, smoothed):
        row["gauss_x"] = "" if np.isnan(values[0]) else str(values[0])
        row["gauss_y"] = "" if np.isnan(values[1]) else str(values[1])
        row["gauss_z"] = "" if np.isnan(values[2]) else str(values[2])

    counts = np.sum(~np.isnan(smoothed), axis=0)
    print(
        "Gaussian smoothing applied to "
        f"{counts[0]} X, {counts[1]} Y, {counts[2]} Z samples"
    )
    return rows


def save_rows(rows, output_csv_path):
    fieldnames = list(rows[0].keys()) if rows else []
    for name in ("filter_status", "filt_x", "filt_y", "filt_z", "gauss_x", "gauss_y", "gauss_z"):
        if name not in fieldnames:
            fieldnames.append(name)

    with open(output_csv_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def detect_markers(frame, tracker, detection_params):
    frame_undistorted = undistort_frame(
        frame,
        TelloCalibration.camera_matrix,
        TelloCalibration.dist_coeffs,
    )
    grayscale = cv2.cvtColor(frame_undistorted, cv2.COLOR_BGR2GRAY)
    magnitude, phase = compute_magnitude_and_phase_response(grayscale, tracker)
    markers = find_marker_peaks_with_phase(
        magnitude,
        phase,
        min_distance=detection_params["min_distance"],
        threshold_relative=detection_params["threshold_relative"],
        threshold_absolute=detection_params["threshold_absolute"],
    )

    if not markers:
        return []

    marker_pixels = np.array([[x, y] for x, y, _, _ in markers], dtype=np.float32)
    raw_pixels = cv2.undistortPoints(
        marker_pixels.reshape(-1, 1, 2),
        TelloCalibration.camera_matrix,
        TelloCalibration.dist_coeffs,
        P=TelloCalibration.camera_matrix,
    )
    return [
        (raw_pixels[i, 0, 0], raw_pixels[i, 0, 1], strength, marker_phase)
        for i, (_, _, strength, marker_phase) in enumerate(markers)
    ]


def matching_markers(markers, detection, n_fold, detection_params):
    if not markers or detection.get("filter_status") != "accepted":
        return markers

    try:
        config_id = int(detection["config_id"])
    except (TypeError, ValueError):
        return markers

    matches = identify_all_constellations_phase_based(
        markers,
        constellation_ids=detection_params["constellation_ids"],
        phase_tolerance=detection_params["phase_tolerance"],
        position_tolerance_mm=detection_params["position_tolerance_mm"],
        min_confidence=detection_params["min_confidence"],
        n_fold=n_fold,
    )
    for match in matches:
        if match["config_id"] == config_id:
            return match.get("matched_markers", markers)
    return markers


def draw_detection(frame, detection):
    status = detection.get("filter_status", "unknown")

    if status == "accepted":
        color = (0, 255, 0)
        cv2.putText(frame, "ACCEPTED", (10, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.75, color, 2)
        try:
            x = float(detection["filt_x"])
            y = float(detection["filt_y"])
            z = float(detection["filt_z"])
            cv2.putText(
                frame,
                f"Position: X={x:+7.1f}  Y={y:+7.1f}  Z={z:+7.1f} mm",
                (10, 100),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                color,
                1,
            )
            cv2.putText(
                frame,
                f"Constellation: {detection.get('config_id', 'N/A')}",
                (10, 125),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                color,
                1,
            )
        except (TypeError, ValueError):
            pass
        return

    if "rejected" in status:
        color = (0, 0, 255)
        cv2.putText(frame, "REJECTED", (10, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.75, color, 2)
        cv2.putText(
            frame,
            status.replace("rejected: ", "Reason: "),
            (10, 95),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            color,
            1,
        )
        return

    cv2.putText(
        frame,
        "NO DETECTION",
        (10, 65),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        (200, 200, 0),
        2,
    )


def draw_markers(frame, markers):
    if not markers:
        return

    points = np.array([[x, y] for x, y, _, _ in markers])
    for x, y, _, _ in markers:
        cv2.circle(frame, (int(x), int(y)), 6, (0, 255, 0), -1)
        cv2.circle(frame, (int(x), int(y)), 6, (0, 200, 0), 2)

    center = np.mean(points, axis=0)
    cv2.circle(frame, (int(center[0]), int(center[1])), 8, (0, 255, 255), -1)
    cv2.circle(frame, (int(center[0]), int(center[1])), 8, (0, 200, 200), 2)


def create_annotated_video(
    video_path,
    output_video_path,
    detections,
    n_fold,
    detection_params,
    max_frames=None,
):
    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    writer = cv2.VideoWriter(
        str(output_video_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height),
    )
    tracker = MarkerTracker(
        order=n_fold,
        kernel_size=detection_params["kernel_size"],
        scale_factor=1.0,
    )

    accepted = 0
    frame_idx = 0
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret or (max_frames and frame_idx >= max_frames):
            break

        if frame_idx < len(detections):
            detection = detections[frame_idx]
            time_s = frame_idx / fps
            cv2.putText(
                frame,
                f"Frame {frame_idx} | {int(time_s // 60):02d}:{int(time_s % 60):02d}",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (255, 255, 255),
                2,
            )

            try:
                markers = detect_markers(frame, tracker, detection_params)
                draw_markers(frame, matching_markers(markers, detection, n_fold, detection_params))
            except cv2.error:
                pass

            draw_detection(frame, detection)
            if detection.get("filter_status") == "accepted":
                accepted += 1

        writer.write(frame)
        frame_idx += 1

    cap.release()
    writer.release()
    return frame_idx, accepted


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
    video_path = Path(video_path)
    output_csv_path = Path(output_csv_path)
    output_video_path = Path(output_video_path)

    if not video_path.exists():
        raise FileNotFoundError(f"Video not found: {video_path}")

    n_fold = FOLD_ORDER[fold_type]
    output_csv_path.parent.mkdir(parents=True, exist_ok=True)
    output_video_path.parent.mkdir(parents=True, exist_ok=True)

    detection_params = params_for_fold(
        n_fold,
        kernel_size=det_kernel_size,
        min_distance=det_min_distance,
        threshold_relative=det_threshold_relative,
        threshold_absolute=det_threshold_absolute,
        phase_tolerance=det_phase_tolerance,
        position_tolerance_mm=det_position_tolerance_mm,
        min_confidence=det_min_confidence,
    )

    print("=" * 80)
    print("CONSTELLATION DETECTION + TEMPORAL FILTERING")
    print("=" * 80)
    print(f"Video: {video_path.name}")
    print(f"Fold type: {fold_type}")
    print(f"Output CSV: {output_csv_path}")
    print(f"Output video: {output_video_path}")
    print()

    temp_log_path = output_csv_path.parent / ".detection_log_temp.csv"
    temp_video_path = output_csv_path.parent / ".detection_video_temp.mp4"

    print("[1/4] Detecting constellations")
    detect_nfold_constellations(
        video_path=video_path,
        n_fold=n_fold,
        output_video_path=str(temp_video_path),
        log_path=str(temp_log_path),
        estimate_pose=True,
        max_frames=max_frames,
        show_preview=show_preview,
        **detection_params,
    )

    print("\n[2/4] Applying temporal and Gaussian filters")
    rows, filtered_xyz = load_and_filter_detections(temp_log_path, threshold_mm)
    rows = add_gaussian_columns(
        rows,
        filtered_xyz,
        gaussian_sigma_x,
        gaussian_sigma_y,
        gaussian_sigma_z,
    )

    print("\n[3/4] Saving filtered poses")
    save_rows(rows, output_csv_path)
    print(f"Saved CSV: {output_csv_path}")

    print("\n[4/4] Creating annotated video")
    frame_count, accepted = create_annotated_video(
        video_path,
        output_video_path,
        rows,
        n_fold,
        detection_params,
        max_frames=max_frames,
    )
    print(f"Saved video: {output_video_path}")
    print(f"Accepted frames: {accepted}/{frame_count}")

    temp_log_path.unlink(missing_ok=True)
    temp_video_path.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description="Run detection and temporal filtering")
    parser.add_argument("video", help="Input video path")
    parser.add_argument("--fold-type", choices=["3fold", "4fold", "5fold"], default="3fold")
    parser.add_argument("--output-csv", "-c", default="temporalfilter/poses_filtered.csv")
    parser.add_argument("--output-video", "-v", default="temporalfilter/annotated_filtered.mp4")
    parser.add_argument("--threshold", "-t", type=float, default=600)
    parser.add_argument("--gaussian-sigma-x", type=float, default=1.5)
    parser.add_argument("--gaussian-sigma-y", type=float, default=2.0)
    parser.add_argument("--gaussian-sigma-z", type=float, default=2.0)
    parser.add_argument("--det-kernel-size", type=int)
    parser.add_argument("--det-min-distance", type=int)
    parser.add_argument("--det-threshold-relative", type=float)
    parser.add_argument("--det-threshold-absolute", type=float)
    parser.add_argument("--det-phase-tolerance", type=float)
    parser.add_argument("--det-position-tolerance-mm", type=float)
    parser.add_argument("--det-min-confidence", type=float)
    parser.add_argument("--max-frames", type=int)
    parser.add_argument("--preview", action="store_true")
    args = parser.parse_args()

    run_full_pipeline(
        video_path=args.video,
        output_csv_path=args.output_csv,
        output_video_path=args.output_video,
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


if __name__ == "__main__":
    main()

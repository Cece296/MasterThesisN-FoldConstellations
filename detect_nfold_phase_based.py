#!/usr/bin/env python3
"""Phase-based detector for 3-, 4-, and 5-fold marker constellations."""

import argparse
from pathlib import Path

import cv2
import numpy as np

from MarkerLocator.MarkerTracker import MarkerTracker
from src.constellation_phase_based import identify_all_constellations_phase_based
from src.detection import (
    compute_magnitude_and_phase_response,
    find_marker_peaks_with_phase,
    undistort_frame,
)
from src.pose_estimation_lm import estimate_pose_lm
from tello_calibration import TelloCalibration


DEFAULTS = {
    3: {
        "kernel_size": 15,
        "min_distance": 30,
        "threshold_relative": 0.4,
        "threshold_absolute": 30.0,
        "phase_tolerance": 7.0,
        "position_tolerance_mm": 15.0,
        "min_confidence": 0.6,
        "constellation_ids": (2, 3),
    },
    4: {
        "kernel_size": 15,
        "min_distance": 30,
        "threshold_relative": 0.5,
        "threshold_absolute": 22.0,
        "phase_tolerance": 7.0,
        "position_tolerance_mm": 15.0,
        "min_confidence": 0.6,
        "constellation_ids": (2, 3),
    },
    5: {
        "kernel_size": 15,
        "min_distance": 30,
        "threshold_relative": 0.5,
        "threshold_absolute": 7.0,
        "phase_tolerance": 7.0,
        "position_tolerance_mm": 15.0,
        "min_confidence": 0.6,
        "constellation_ids": (2, 3),
    },
}


def params_for_fold(
    n_fold,
    kernel_size=None,
    min_distance=None,
    threshold_relative=None,
    threshold_absolute=None,
    phase_tolerance=None,
    position_tolerance_mm=None,
    min_confidence=None,
):
    params = dict(DEFAULTS[n_fold])
    overrides = {
        "kernel_size": kernel_size,
        "min_distance": min_distance,
        "threshold_relative": threshold_relative,
        "threshold_absolute": threshold_absolute,
        "phase_tolerance": phase_tolerance,
        "position_tolerance_mm": position_tolerance_mm,
        "min_confidence": min_confidence,
    }
    for key, value in overrides.items():
        if value is not None:
            params[key] = value
    return params


def write_log_row(log_file, frame_idx, fps, markers, match_info=None, pose=None):
    if log_file is None:
        return

    time_seconds = frame_idx / fps
    if match_info is None:
        log_file.write(f"{frame_idx},{time_seconds:.6f},{len(markers)},,,,,,,,,,\n")
        return

    config_id = match_info["config_id"]
    confidence = match_info["confidence"]
    avg_error = match_info["avg_error_mm"]

    if pose is None:
        log_file.write(
            f"{frame_idx},{time_seconds:.6f},{len(markers)},{config_id},"
            f"{confidence:.6f},{avg_error:.4f},,,,,,\n"
        )
        return

    x, y, z = pose["cam_pos_relative_mm"]
    log_file.write(
        f"{frame_idx},{time_seconds:.6f},{len(markers)},{config_id},"
        f"{confidence:.6f},{avg_error:.4f},"
        f"{x:.4f},{y:.4f},{z:.4f},"
        f"{pose['roll_deg']:.4f},{pose['pitch_deg']:.4f},"
        f"{pose['yaw_deg']:.4f},{pose['reproj_err_px']:.6f}\n"
    )


def draw_markers(frame, markers, color=(0, 200, 255), radius=5):
    for x, y, _, _ in markers:
        cv2.circle(frame, (int(x), int(y)), radius, color, -1)


def draw_match(frame, match_info):
    for x, y, _, phase in match_info["matched_markers"]:
        cv2.circle(frame, (int(x), int(y)), 8, (0, 255, 0), 2)
        angle = np.radians(phase)
        end = (int(x + 20 * np.cos(angle)), int(y + 20 * np.sin(angle)))
        cv2.line(frame, (int(x), int(y)), end, (0, 0, 255), 2)

    cv2.putText(
        frame,
        f"Config {match_info['config_id']}",
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 0),
        2,
    )
    cv2.putText(
        frame,
        f"Conf: {match_info['confidence']:.1%}",
        (10, 70),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 0),
        2,
    )


def print_pose_row(frame_idx, markers, match_info, pose):
    config_id = match_info["config_id"]
    confidence = match_info["confidence"]
    avg_error = match_info["avg_error_mm"]

    if pose is None:
        print(
            f"{frame_idx:<8} {len(markers):<10} {'Config ' + str(config_id):<10} "
            f"{confidence:>6.1%}  {avg_error:>6.2f}  pose failed"
        )
        return

    x, y, z = pose["cam_pos_relative_mm"]
    print(
        f"{frame_idx:<8} {len(markers):<10} {'Config ' + str(config_id):<10} "
        f"{confidence:>6.1%}  {avg_error:>6.2f}  "
        f"{x:>+8.1f} {y:>+8.1f} {z:>8.1f}  {pose['reproj_err_px']:>8.3f}"
    )


def detect_nfold_constellations(
    video_path,
    n_fold,
    output_video_path=None,
    log_path=None,
    kernel_size=15,
    min_distance=30,
    threshold_relative=0.5,
    threshold_absolute=30.0,
    phase_tolerance=7.0,
    position_tolerance_mm=15.0,
    min_confidence=0.6,
    constellation_ids=(2, 3),
    max_frames=None,
    show_preview=False,
    markers_only=False,
    estimate_pose=False,
    debug_strengths=False,
):
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    mode = "marker detection" if markers_only else "constellation detection"
    print(f"{n_fold}-fold {mode}: {Path(video_path).name}")
    print(f"  {width}x{height}, {fps:.2f} fps, {frame_count} frames")
    print(f"  kernel={kernel_size}, min_dist={min_distance}, thresh_abs={threshold_absolute}")
    if not markers_only:
        print(f"  constellation_ids={tuple(constellation_ids)}")
        print(f"  phase_tol={phase_tolerance} deg, pos_tol={position_tolerance_mm} mm")
        if estimate_pose:
            print("  pose estimation: enabled (LM)")
    print()

    tracker = MarkerTracker(order=n_fold, kernel_size=kernel_size, scale_factor=1.0)
    camera_matrix = TelloCalibration.camera_matrix
    dist_coeffs = TelloCalibration.dist_coeffs

    writer = None
    if output_video_path:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(output_video_path), fourcc, fps, (width, height))

    log_file = None
    if log_path and not markers_only:
        log_file = open(log_path, "w", encoding="utf-8")
        log_file.write(
            "frame,time_seconds,n_markers,config_id,confidence,avg_error_mm,"
            "x_mm,y_mm,z_mm,roll_deg,pitch_deg,yaw_deg,reproj_err_px\n"
        )

    stats = {
        "marker_counts": [],
        "matches": 0,
        "confidences": [],
        "position_errors": [],
        "pose_results": [],
    }

    if markers_only:
        print(f"{'Frame':<8} {'Markers':<10}")
    else:
        print(
            f"{'Frame':<8} {'Markers':<10} {'Config':<10} {'Conf':<8} "
            f"{'Err mm':<8} {'X mm':<9} {'Y mm':<9} {'Z mm':<9} {'Reproj px':<10}"
        )
    print("-" * 50)

    frame_idx = 0
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret or (max_frames and frame_idx >= max_frames):
            break

        frame_undistorted = undistort_frame(frame, camera_matrix, dist_coeffs)
        grayscale = cv2.cvtColor(frame_undistorted, cv2.COLOR_BGR2GRAY)
        magnitude, phase = compute_magnitude_and_phase_response(grayscale, tracker)
        markers = find_marker_peaks_with_phase(
            magnitude,
            phase,
            min_distance=min_distance,
            threshold_relative=threshold_relative,
            threshold_absolute=threshold_absolute,
            debug_strengths=debug_strengths,
        )

        stats["marker_counts"].append(len(markers))
        vis_frame = frame_undistorted.copy()
        draw_markers(vis_frame, markers)

        if markers_only:
            cv2.putText(
                vis_frame,
                f"Markers: {len(markers)}",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 200, 255),
                2,
            )
            print(f"{frame_idx:<8} {len(markers):<10}")
        else:
            matches = identify_all_constellations_phase_based(
                markers,
                constellation_ids=tuple(constellation_ids),
                phase_tolerance=phase_tolerance,
                position_tolerance_mm=position_tolerance_mm,
                min_confidence=min_confidence,
                n_fold=n_fold,
            )

            if not matches:
                cv2.putText(
                    vis_frame,
                    "No match",
                    (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 0, 255),
                    2,
                )
                print(f"{frame_idx:<8} {len(markers):<10} {'None':<10} {'-':<8}")
                write_log_row(log_file, frame_idx, fps, markers)

            for match_info in matches:
                stats["matches"] += 1
                stats["confidences"].append(match_info["confidence"])
                stats["position_errors"].append(match_info["avg_error_mm"])
                draw_match(vis_frame, match_info)

                pose = None
                if estimate_pose:
                    pose = estimate_pose_lm(match_info, match_info["config_id"], camera_matrix, dist_coeffs)
                    if pose:
                        stats["pose_results"].append(pose)
                        x, y, z = pose["cam_pos_relative_mm"]
                        cv2.putText(
                            vis_frame,
                            f"X:{x:+.0f} Y:{y:+.0f} Z:{z:.0f} mm",
                            (10, 110),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.65,
                            (255, 200, 0),
                            2,
                        )
                        cv2.putText(
                            vis_frame,
                            f"Reproj: {pose['reproj_err_px']:.2f} px",
                            (10, 145),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.65,
                            (255, 200, 0),
                            2,
                        )
                print_pose_row(frame_idx, markers, match_info, pose)
                write_log_row(log_file, frame_idx, fps, markers, match_info, pose)

        if writer:
            writer.write(vis_frame)
        if show_preview:
            cv2.imshow(f"{n_fold}-fold detection", vis_frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

        frame_idx += 1

    cap.release()
    if writer:
        writer.release()
    if log_file:
        log_file.close()
    cv2.destroyAllWindows()

    print()
    print(f"Summary ({frame_idx} frames)")
    if stats["marker_counts"]:
        print(f"  Avg markers: {np.mean(stats['marker_counts']):.2f}")
    if not markers_only and frame_idx:
        print(f"  Match rate:  {100 * stats['matches'] / frame_idx:.1f}%")
        if stats["confidences"]:
            print(f"  Avg confidence: {np.mean(stats['confidences']):.1%}")
            print(f"  Avg error:      {np.mean(stats['position_errors']):.2f} mm")
        if estimate_pose and stats["pose_results"]:
            zs = [pose["cam_pos_relative_mm"][2] for pose in stats["pose_results"]]
            print(f"  Pose frames:    {len(stats['pose_results'])}")
            print(f"  Avg Z: {np.mean(zs):.1f} mm  (range {np.min(zs):.0f} to {np.max(zs):.0f} mm)")
    if output_video_path:
        print(f"  Saved video: {output_video_path}")
    if log_path:
        print(f"  Saved log:   {log_path}")

    return stats


def main():
    parser = argparse.ArgumentParser(description="Detect N-fold marker constellations")
    parser.add_argument("video", help="Input video path")
    parser.add_argument("--fold", type=int, choices=[3, 4, 5], default=3)
    parser.add_argument("--output", "-o", help="Output annotated video path")
    parser.add_argument("--log", help="Output CSV log path")
    parser.add_argument("--max-frames", type=int)
    parser.add_argument("--preview", action="store_true")
    parser.add_argument("--pose", action="store_true")
    parser.add_argument("--markers-only", action="store_true")
    parser.add_argument("--debug-strengths", action="store_true")
    args = parser.parse_args()

    params = params_for_fold(args.fold)
    detect_nfold_constellations(
        args.video,
        n_fold=args.fold,
        output_video_path=args.output,
        log_path=args.log,
        max_frames=args.max_frames,
        show_preview=args.preview,
        markers_only=args.markers_only,
        estimate_pose=args.pose,
        debug_strengths=args.debug_strengths,
        **params,
    )


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Detect 5-fold marker constellations using phase-based matching."""

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent / "camera-calibration-with-large-chessboards"))
from MarkerLocator.MarkerTracker import MarkerTracker

from src.detection import (
    compute_magnitude_and_phase_response,
    find_marker_peaks_with_phase,
    undistort_frame,
)
from src.constellation_phase_based import (
    identify_all_constellations_phase_based,
    CONSTELLATION_CONFIGS,
)
from src.pose_estimation_lm import estimate_pose_lm
from tello_calibration import TelloCalibration


def detect_5fold_constellations(
    video_path,
    output_video_path=None,
    log_path=None,
    kernel_size=15,
    min_distance=20,
    threshold_relative=0.6,
    threshold_absolute=7.0,
    phase_tolerance=8.0,
    position_tolerance_mm=30.0,
    min_confidence=0.6,
    max_frames=None,
    show_preview=False,
    markers_only=False,
    estimate_pose=False,
    debug_strengths=False,
    constellation_ids=(2, 3, 4, 5),
):
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {video_path}")

    fps         = cap.get(cv2.CAP_PROP_FPS)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width       = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height      = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    mode = "marker detection" if markers_only else "constellation detection"
    print(f"5-fold {mode}: {Path(video_path).name}")
    print(f"  {width}x{height}, {fps:.2f} fps, {frame_count} frames")
    print(f"  kernel={kernel_size}, min_dist={min_distance}, thresh_abs={threshold_absolute}")
    if not markers_only:
        print(f"  constellation_ids={tuple(constellation_ids)}")
        print(f"  phase_tol={phase_tolerance} deg, pos_tol={position_tolerance_mm} mm")
        if estimate_pose:
            print(f"  pose estimation: enabled (LM)")
    print()

    tracker       = MarkerTracker(order=5, kernel_size=kernel_size, scale_factor=1.0)
    camera_matrix = TelloCalibration.camera_matrix
    dist_coeffs   = TelloCalibration.dist_coeffs

    writer = None
    if output_video_path:
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        writer = cv2.VideoWriter(str(output_video_path), fourcc, fps, (width, height))

    log_file = None
    if log_path and not markers_only:
        log_file = open(log_path, "w")
        if estimate_pose:
            log_file.write("frame,time_seconds,n_markers,config_id,confidence,avg_error_mm,"
                           "x_mm,y_mm,z_mm,roll_deg,pitch_deg,yaw_deg,reproj_err_px\n")
        else:
            log_file.write("frame,time_seconds,n_markers,config_id,confidence,avg_error_mm\n")

    stats = {
        'total_markers':        [],
        'constellations_found': {2: 0, 3: 0, 4: 0, 5: 0, None: 0},
        'confidences':          [],
        'position_errors':      [],
        'pose_results':         [],
    }

    if markers_only:
        print(f"{'Frame':<8} {'Markers':<10}")
    elif estimate_pose:
        print(f"{'Frame':<8} {'Markers':<10} {'Config':<10} {'Conf':<8} {'Err mm':<8} "
              f"{'X mm':<9} {'Y mm':<9} {'Z mm':<9} {'Reproj px':<10}")
    else:
        print(f"{'Frame':<8} {'Markers':<10} {'Config':<10} {'Confidence':<12} {'Error (mm)':<12}")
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
            magnitude, phase, min_distance=min_distance,
            threshold_relative=threshold_relative,
            threshold_absolute=threshold_absolute,
            debug_strengths=debug_strengths,
        )

        stats['total_markers'].append(len(markers))

        vis_frame = frame_undistorted.copy()
        for x, y, _, _ in markers:
            cv2.circle(vis_frame, (int(x), int(y)), 5, (0, 200, 255), -1)

        if markers_only:
            cv2.putText(vis_frame, f"Markers: {len(markers)}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 200, 255), 2)
            print(f"{frame_idx:<8} {len(markers):<10}")
        else:
            # Detect ALL constellations in the frame (may be multiple if visible)
            all_matches = identify_all_constellations_phase_based(
                markers,
                constellation_ids=tuple(constellation_ids),
                phase_tolerance=phase_tolerance,
                position_tolerance_mm=position_tolerance_mm,
                min_confidence=min_confidence,
                n_fold=5,
            )

            # Log each detected constellation
            for match_info in all_matches:
                config_id = match_info['config_id']
                stats['constellations_found'][config_id] += 1

                confidence      = match_info['confidence']
                avg_error       = match_info['avg_error_mm']
                matched_markers = match_info['matched_markers']

                stats['confidences'].append(confidence)
                stats['position_errors'].append(avg_error)

                for x, y, _, marker_phase in matched_markers:
                    cv2.circle(vis_frame, (int(x), int(y)), 8, (0, 255, 0), 2)
                    angle_rad = np.radians(marker_phase)
                    end_x = int(x + 20 * np.cos(angle_rad))
                    end_y = int(y + 20 * np.sin(angle_rad))
                    cv2.line(vis_frame, (int(x), int(y)), (end_x, end_y), (0, 0, 255), 2)

                cv2.putText(vis_frame, f"Config {config_id}", (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                cv2.putText(vis_frame, f"Conf: {confidence:.1%}", (10, 70),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

                # ── Pose estimation ───────────────────────────────────────
                pose = None
                if estimate_pose:
                    pose = estimate_pose_lm(match_info, config_id, camera_matrix, dist_coeffs)
                    if pose:
                        stats['pose_results'].append(pose)
                        cx, cy, cz = pose["cam_pos_relative_mm"]
                        reproj     = pose["reproj_err_px"]
                        cv2.putText(vis_frame, f"X:{cx:+.0f} Y:{cy:+.0f} Z:{cz:.0f} mm",
                                    (10, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 200, 0), 2)
                        cv2.putText(vis_frame, f"Reproj: {reproj:.2f} px",
                                    (10, 145), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 200, 0), 2)
                        print(f"{frame_idx:<8} {len(markers):<10} {'Config '+str(config_id):<10} "
                              f"{confidence:>6.1%}  {avg_error:>6.2f}  "
                              f"{cx:>+8.1f} {cy:>+8.1f} {cz:>8.1f}  {reproj:>8.3f}")
                        if log_file:
                            time_seconds = frame_idx / fps
                            log_file.write(f"{frame_idx},{time_seconds:.6f},{len(markers)},{config_id},"
                                           f"{confidence:.6f},{avg_error:.4f},"
                                           f"{cx:.4f},{cy:.4f},{cz:.4f},"
                                           f"{pose['roll_deg']:.4f},{pose['pitch_deg']:.4f},"
                                           f"{pose['yaw_deg']:.4f},{reproj:.6f}\n")
                    else:
                        print(f"{frame_idx:<8} {len(markers):<10} {'Config '+str(config_id):<10} "
                              f"{confidence:>6.1%}  {avg_error:>6.2f}  {'pose failed'}")
                        if log_file:
                            time_seconds = frame_idx / fps
                            log_file.write(f"{frame_idx},{time_seconds:.6f},{len(markers)},{config_id},"
                                           f"{confidence:.6f},{avg_error:.4f},"
                                           f",,,,,,\n")
                else:
                    print(f"{frame_idx:<8} {len(markers):<10} {'Config '+str(config_id):<10} {confidence:>10.1%} {avg_error:>10.2f}")
                    if log_file:
                        time_seconds = frame_idx / fps
                        log_file.write(f"{frame_idx},{time_seconds:.6f},{len(markers)},{config_id},"
                                       f"{confidence:.6f},{avg_error:.4f}\n")
            
            # Only log "no match" if no constellations were detected
            if not all_matches:
                cv2.putText(vis_frame, "No match", (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
                print(f"{frame_idx:<8} {len(markers):<10} {'None':<10} {'-':<12} {'-':<12}")
                if log_file:
                    time_seconds = frame_idx / fps
                    if estimate_pose:
                        log_file.write(f"{frame_idx},{time_seconds:.6f},{len(markers)},,,,,,,,,, \n")
                    else:
                        log_file.write(f"{frame_idx},{time_seconds:.6f},{len(markers)},,, \n")

        if writer:
            writer.write(vis_frame)

        if show_preview:
            cv2.imshow('5-fold Detection', vis_frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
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
    print(f"  Avg markers: {np.mean(stats['total_markers']):.2f}")
    if not markers_only:
        matched_frames = frame_idx - stats['constellations_found'][None]
        match_rate = (matched_frames / frame_idx * 100) if frame_idx > 0 else 0
        print(f"  Match rate:  {match_rate:.1f}%")
        if stats['confidences']:
            print(f"  Avg confidence: {np.mean(stats['confidences']):.1%}")
            print(f"  Avg error:      {np.mean(stats['position_errors']):.2f} mm")
        if estimate_pose and stats['pose_results']:
            zs = [
                p["cam_pos_relative_mm"][2]
                for p in stats['pose_results']
                if p.get("cam_pos_relative_mm") is not None
            ]
            print(f"  Pose frames:    {len(stats['pose_results'])}")
            if zs:
                print(f"  Avg Z (depth): {np.mean(zs):.1f} mm  (range {np.min(zs):.0f}-{np.max(zs):.0f} mm)")
    if output_video_path:
        print(f"  Saved video: {output_video_path}")
    if log_path:
        print(f"  Saved log:   {log_path}")

    return stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Detect 5-fold marker constellations')
    parser.add_argument('video', type=str, help='Input video path')
    parser.add_argument('--output', '-o', type=str, help='Output annotated video path')
    parser.add_argument('--log', type=str, help='Output CSV log path (pose data)')
    parser.add_argument('--kernel-size', type=int, default=15)
    parser.add_argument('--min-distance', type=int, default=20)
    parser.add_argument('--threshold-abs', type=float, default=7.0)
    parser.add_argument('--phase-tolerance', type=float, default=8.0)
    parser.add_argument('--position-tolerance', type=float, default=15.0)
    parser.add_argument('--min-confidence', type=float, default=0.6, help='Minimum match confidence (default: 0.6)')
    parser.add_argument('--max-frames', type=int)
    parser.add_argument('--preview', action='store_true')
    parser.add_argument('--pose', action='store_true', help='Estimate 6-DoF pose via LM')
    parser.add_argument('--markers-only', action='store_true', help='Only detect markers, skip constellation matching')
    parser.add_argument('--debug-strengths', action='store_true', help='Print top-10 peak strengths per frame to help choose threshold_absolute')

    args = parser.parse_args()

    detect_5fold_constellations(
        args.video,
        output_video_path=args.output,
        log_path=args.log,
        kernel_size=args.kernel_size,
        min_distance=args.min_distance,
        threshold_absolute=args.threshold_abs,
        phase_tolerance=args.phase_tolerance,
        position_tolerance_mm=args.position_tolerance,
        min_confidence=args.min_confidence,
        max_frames=args.max_frames,
        show_preview=args.preview,
        estimate_pose=args.pose,
        markers_only=args.markers_only,
        debug_strengths=args.debug_strengths,
    )

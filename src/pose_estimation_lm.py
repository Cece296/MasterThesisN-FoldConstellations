"""Pose estimation relative to a detected constellation."""

import cv2
import numpy as np
from typing import Dict, Optional, Tuple

from constellation_templates import template_points
from src.constellation_phase_based import CONSTELLATION_CONFIGS


def rotation_matrix_to_euler(R: np.ndarray) -> Tuple[float, float, float]:
    """Convert a rotation matrix to roll, pitch, yaw in degrees."""
    sy = np.sqrt(R[0, 0] ** 2 + R[1, 0] ** 2)
    singular = sy < 1e-6

    if not singular:
        roll  = np.arctan2( R[2, 1],  R[2, 2])
        pitch = np.arctan2(-R[2, 0],  sy)
        yaw   = np.arctan2( R[1, 0],  R[0, 0])
    else:
        roll  = np.arctan2(-R[1, 2],  R[1, 1])
        pitch = np.arctan2(-R[2, 0],  sy)
        yaw   = 0.0

    return float(np.degrees(roll)), float(np.degrees(pitch)), float(np.degrees(yaw))


def estimate_pose_lm(
    match_info: Dict,
    config_id: int,
    camera_matrix: np.ndarray,
    dist_coeffs: np.ndarray,
    min_points: int = 4,
) -> Optional[Dict]:
    if config_id not in CONSTELLATION_CONFIGS:
        return None

    matched_markers = match_info.get("matched_markers", [])
    if len(matched_markers) < min_points:
        return None

    image_points = np.array([[m[0], m[1]] for m in matched_markers], dtype=np.float32)
    matched_template_indices = match_info.get("matched_template_indices")

    template_3d = template_points(config_id)
    if matched_template_indices is not None:
        indices = np.array(matched_template_indices[:len(image_points)], dtype=int)
        valid = (indices >= 0) & (indices < len(template_3d))
        object_points = template_3d[indices[valid]]
        image_points = image_points[valid]
    else:
        object_points = template_3d[:len(matched_markers)]

    if len(image_points) < min_points or len(object_points) < min_points:
        return None

    ok, rvec, tvec = cv2.solvePnP(
        object_points,
        image_points,
        camera_matrix,
        dist_coeffs,
        flags=cv2.SOLVEPNP_EPNP,
    )
    if not ok:
        return None

    rvec, tvec = cv2.solvePnPRefineLM(
        object_points,
        image_points,
        camera_matrix,
        dist_coeffs,
        rvec,
        tvec,
    )

    proj, _ = cv2.projectPoints(object_points, rvec, tvec, camera_matrix, dist_coeffs)
    proj = proj.reshape(-1, 2)
    reproj_err = float(np.sqrt(np.mean(np.sum((image_points - proj) ** 2, axis=1))))

    if reproj_err > 2.0:
        return None
    
    depth = float(tvec[2, 0]) if tvec.shape == (3, 1) else float(tvec[2])
    if not (300 <= depth <= 5000):
        return None

    R, _ = cv2.Rodrigues(rvec)
    roll, pitch, yaw = rotation_matrix_to_euler(R)

    tvec_flat = tvec.flatten()
    distance = float(np.linalg.norm(tvec_flat))
    cam_pos_relative = (-R.T @ tvec_flat.reshape(3, 1)).flatten()

    return {
        "tvec":                  tvec_flat,
        "rvec":                  rvec.flatten(),
        "rotation_mat":          R,
        "roll_deg":              roll,
        "pitch_deg":             pitch,
        "yaw_deg":               yaw,
        "distance_mm":           distance,
        "cam_pos_relative_mm":   cam_pos_relative,
        "reproj_err_px":         reproj_err,
        "n_points":              len(matched_markers),
        "frame":                 "template",
    }

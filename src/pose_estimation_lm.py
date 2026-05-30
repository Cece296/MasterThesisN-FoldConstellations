"""
Levenberg-Marquardt pose estimation relative to a single constellation.

Uses cv2.solvePnP with EPNP followed by cv2.solvePnPRefineLM for refinement.

This implementation:
1. Assumes matched_markers are in order corresponding to template_3d
2. Uses EPNP algorithm (stable for 4-5 points) 
3. Refines with Levenberg-Marquardt
4. Validates with reprojection error and depth range checks

NOTE: This is RELATIVE pose only. World-frame positioning is done separately.
"""

import cv2
import numpy as np
from typing import Dict, List, Optional, Tuple

from src.constellation_phase_based import CONSTELLATION_CONFIGS

# Try to import corrected templates
try:
    import sys
    from pathlib import Path
    master_root = Path(__file__).parent.parent.parent
    sys.path.insert(0, str(master_root))
    from constellation_templates_corrected import get_template_3d_points
    USE_CORRECTED_TEMPLATES = True
except ImportError:
    USE_CORRECTED_TEMPLATES = False


def rotation_matrix_to_euler(R: np.ndarray) -> Tuple[float, float, float]:
    """
    Convert a 3x3 rotation matrix to roll/pitch/yaw in degrees (ZYX convention).

    Returns:
        (roll, pitch, yaw) in degrees
    """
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
    world_marker_positions: Optional[Dict[str, np.ndarray]] = None,
) -> Optional[Dict]:
    """
    Estimate 6-DoF pose (camera position + orientation) relative to a constellation.

    Uses direct correspondence from matched_markers to template positions.

    Args:
        match_info:               Dict with 'matched_markers' (list of (x,y,...) tuples)
        config_id:                Constellation config key (2, 3, 4, or 5)
        camera_matrix:            3×3 intrinsic matrix
        dist_coeffs:              Distortion coefficients
        min_points:               Minimum matched points required (default 4)
        world_marker_positions:   Optional Dict with OptiTrack world coordinates

    Returns:
        Dict with keys: tvec, rvec, rotation_mat, roll_deg, pitch_deg, yaw_deg,
                       distance_mm, cam_pos_relative_mm, reproj_err_px, n_points, frame
        or None if estimation failed.
    """
    if config_id not in CONSTELLATION_CONFIGS:
        return None

    matched_markers = match_info.get("matched_markers", [])
    if len(matched_markers) < min_points:
        return None

    # Build 2D image points. The matcher may return an explicit template index
    # for each detected marker; use it so solvePnP receives true 2D/3D
    # correspondences even when the match starts from a nonzero anchor.
    image_points = np.array([[m[0], m[1]] for m in matched_markers], dtype=np.float32)
    matched_template_indices = match_info.get("matched_template_indices")
    
    # Build 3D object points
    # Try corrected templates first, fall back to config positions
    if USE_CORRECTED_TEMPLATES and config_id in [2, 3, 4, 5]:
        try:
            template_3d = get_template_3d_points(config_id)
            if matched_template_indices is not None:
                indices = np.array(matched_template_indices[:len(image_points)], dtype=int)
                valid = (indices >= 0) & (indices < len(template_3d))
                object_points = np.array(template_3d[indices[valid]], dtype=np.float32)
                image_points = image_points[valid]
            else:
                n_to_use = min(len(matched_markers), len(template_3d))
                object_points = np.array(template_3d[:n_to_use], dtype=np.float32)
                image_points = image_points[:n_to_use]
        except Exception:
            template_positions = CONSTELLATION_CONFIGS[config_id]["positions_mm"]
            if matched_template_indices is not None:
                indices = np.array(matched_template_indices[:len(image_points)], dtype=int)
                valid = (indices >= 0) & (indices < len(template_positions))
                object_points = np.array(
                    [[template_positions[i][0], template_positions[i][1], 0.0] for i in indices[valid]],
                    dtype=np.float32,
                )
                image_points = image_points[valid]
            else:
                object_points = np.array([[p[0], p[1], 0.0] for p in template_positions[:len(matched_markers)]],
                                          dtype=np.float32)
    else:
        template_positions = CONSTELLATION_CONFIGS[config_id]["positions_mm"]
        if matched_template_indices is not None:
            indices = np.array(matched_template_indices[:len(image_points)], dtype=int)
            valid = (indices >= 0) & (indices < len(template_positions))
            object_points = np.array(
                [[template_positions[i][0], template_positions[i][1], 0.0] for i in indices[valid]],
                dtype=np.float32,
            )
            image_points = image_points[valid]
        else:
            object_points = np.array([[p[0], p[1], 0.0] for p in template_positions[:len(matched_markers)]],
                                      dtype=np.float32)

    if len(image_points) < min_points or len(object_points) < min_points:
        return None

    # ── Step 1: Initial estimate with EPNP (works with 4+ points) ──
    ok, rvec, tvec = cv2.solvePnP(
        object_points,
        image_points,
        camera_matrix,
        dist_coeffs,
        flags=cv2.SOLVEPNP_EPNP,
    )
    if not ok:
        return None

    # ── Step 2: Refine with Levenberg-Marquardt ───────────────────────────────
    rvec, tvec = cv2.solvePnPRefineLM(
        object_points,
        image_points,
        camera_matrix,
        dist_coeffs,
        rvec,
        tvec,
    )

    # ── Step 3: Compute reprojection error ──────────────────────────────────────
    proj, _ = cv2.projectPoints(object_points, rvec, tvec, camera_matrix, dist_coeffs)
    proj = proj.reshape(-1, 2)
    reproj_err = float(np.sqrt(np.mean(np.sum((image_points - proj) ** 2, axis=1))))

    # ── Step 4: Validate pose ──────────────────────────────────────────────────
    # Check reprojection error
    if reproj_err > 2.0:  # 2 pixels max error
        return None
    
    # Check depth range
    depth = float(tvec[2, 0]) if tvec.shape == (3, 1) else float(tvec[2])
    if not (300 <= depth <= 5000):  # Must be in reasonable range
        return None

    # ── Step 5: Derived quantities ──────────────────────────────────────────────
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

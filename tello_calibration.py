#!/usr/bin/env python3
"""
Tello Drone Camera Calibration Parameters
=========================================

Calibration data from video recording: 20260319_151223_tello_recording.mp4
Method: Large Chessboard calibration with video-based extraction
RMS Reprojection Error: 0.664012 pixels
Frames used: 12 out of 18 extracted frames

Camera: Tello Drone
Resolution: 960x720
"""

import numpy as np


class TelloCalibration:
    """Calibration parameters for Tello drone camera."""
    
    # Camera matrix (intrinsic parameters)
    # fx, fy: focal lengths (pixels)
    # cx, cy: principal point offset (pixels)
    camera_matrix = np.array([
        [918.0864090702262, 0.0, 460.16929705581555],
        [0.0, 914.127237003332, 350.9189660126361],
        [0.0, 0.0, 1.0]
    ], dtype=np.float64)
    
    # Distortion coefficients
    # k1, k2: radial distortion
    # p1, p2: tangential distortion
    # k3: additional radial distortion
    dist_coeffs = np.array([
        0.08131965976985218,
        -0.7060999721658086,
        -0.0012175200537118305,
        -0.00025654574674465032,
        1.8378478770299875
    ], dtype=np.float64)
    
    # Image resolution
    image_width = 960
    image_height = 720
    
    # Calibration quality metrics
    rms_error = 0.664012  # pixels
    num_frames_used = 12
    num_frames_total = 18
    
    @classmethod
    def get_camera_matrix(cls):
        """Return camera calibration matrix."""
        return cls.camera_matrix.copy()
    
    @classmethod
    def get_distortion_coefficients(cls):
        """Return distortion coefficients."""
        return cls.dist_coeffs.copy()
    
    @classmethod
    def get_calibration_info(cls):
        """Return calibration metadata."""
        return {
            'source': '20260319_151223_tello_recording.mp4',
            'method': 'Large Chessboard (video)',
            'rms_error': cls.rms_error,
            'frames_used': cls.num_frames_used,
            'frames_total': cls.num_frames_total,
            'resolution': (cls.image_width, cls.image_height),
            'camera': 'Tello Drone'
        }


# For easy import in other scripts
camera_matrix = TelloCalibration.camera_matrix
dist_coeffs = TelloCalibration.dist_coeffs


if __name__ == "__main__":
    print("Tello Camera Calibration Parameters")
    print("=" * 50)
    print()
    print("Camera Matrix:")
    print(camera_matrix)
    print()
    print("Distortion Coefficients:")
    print(dist_coeffs)
    print()
    print("Calibration Info:")
    info = TelloCalibration.get_calibration_info()
    for key, val in info.items():
        print(f"  {key}: {val}")

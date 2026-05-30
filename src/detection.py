"""Marker detection using N-fold symmetry convolution."""

import cv2
import numpy as np
from scipy.ndimage import maximum_filter


def _refine_peak_location_subpixel(magnitude, peak_y, peak_x, window_size=5):
    """
    Refine peak location to sub-pixel accuracy using weighted centroid + parabolic fitting.
    
    Uses two methods:
    1. Weighted centroid within a tight window around the peak
    2. Parabolic fitting for subpixel precision
    
    Args:
        magnitude: 2D array of response magnitudes
        peak_y, peak_x: Integer pixel coordinates of detected peak
        window_size: Size of neighborhood to fit (must be odd, default 5x5 for better fit)
    
    Returns:
        (refined_x, refined_y) tuple with sub-pixel accuracy
    """
    h, w = magnitude.shape
    half_win = window_size // 2
    
    # Extract neighborhood around peak
    y_min = max(0, peak_y - half_win)
    y_max = min(h, peak_y + half_win + 1)
    x_min = max(0, peak_x - half_win)
    x_max = min(w, peak_x + half_win + 1)
    
    neighborhood = magnitude[y_min:y_max, x_min:x_max]
    
    if neighborhood.size < 9:  # Need at least 3x3 for fitting
        return float(peak_x), float(peak_y)
    
    # Method 1: Weighted centroid (more robust for symmetric peaks)
    # Find the maximum and use it to weight nearby pixels
    local_max = np.max(neighborhood)
    if local_max > 0:
        # Use Gaussian-like weighting: give more weight to pixels closer to peak value
        weights = neighborhood / local_max
        weights = np.maximum(weights, 0.1)  # Minimum weight to include all pixels
        
        # Create coordinate grids
        local_h, local_w = neighborhood.shape
        yy, xx = np.meshgrid(np.arange(local_w), np.arange(local_h))
        
        # Weighted centroid
        sum_weights = np.sum(weights)
        centroid_x = np.sum(xx * weights) / sum_weights
        centroid_y = np.sum(yy * weights) / sum_weights
        
        # Convert to image coordinates
        refined_x = centroid_x + x_min
        refined_y = centroid_y + y_min
    else:
        refined_x = float(peak_x)
        refined_y = float(peak_y)
    
    # Method 2: Parabolic fitting for additional precision
    # Create coordinate arrays relative to centroid
    local_h, local_w = neighborhood.shape
    yy, xx = np.meshgrid(np.arange(local_w), np.arange(local_h))
    
    # Flatten for fitting
    xx_flat = xx.ravel()
    yy_flat = yy.ravel()
    zz_flat = neighborhood.ravel()
    
    # Fit 2D parabola: z = a*x^2 + b*y^2 + c*x*y + d*x + e*y + f
    A = np.column_stack([xx_flat**2, yy_flat**2, xx_flat*yy_flat, xx_flat, yy_flat, np.ones(len(xx_flat))])
    try:
        coeffs, _, _, _ = np.linalg.lstsq(A, zz_flat, rcond=None)
        a, b, c, d, e, f = coeffs
        
        # Find the peak of the fitted parabola
        # d(z)/dx = 2*a*x + c*y + d = 0
        # d(z)/dy = 2*b*y + c*x + e = 0
        # Solve the linear system
        denom = 4*a*b - c**2
        if abs(denom) > 1e-6 and a > 0 and b > 0:  # Ensure concave parabola
            local_x_refined = (c*e - 2*b*d) / denom
            local_y_refined = (c*d - 2*a*e) / denom
            
            # Convert to image coordinates
            refined_x_parabolic = local_x_refined + x_min
            refined_y_parabolic = local_y_refined + y_min
            
            # Average the two methods (centroid + parabola fit)
            # Weight parabola fit more heavily if it's close to centroid
            dist_to_centroid = np.sqrt((refined_x_parabolic - refined_x)**2 + 
                                       (refined_y_parabolic - refined_y)**2)
            if dist_to_centroid < half_win:  # Parabola fit is reasonable
                # Blend: 60% parabola, 40% centroid
                refined_x = 0.6 * refined_x_parabolic + 0.4 * refined_x
                refined_y = 0.6 * refined_y_parabolic + 0.4 * refined_y
    except (np.linalg.LinAlgError, ValueError):
        pass
    
    # Clamp to reasonable bounds (should be near original peak)
    refined_x = np.clip(refined_x, peak_x - half_win - 0.5, peak_x + half_win + 0.5)
    refined_y = np.clip(refined_y, peak_y - half_win - 0.5, peak_y + half_win + 0.5)
    
    return float(refined_x), float(refined_y)


def find_marker_peaks(
    magnitude,
    min_distance=30,
    threshold_relative=0.5,
    threshold_absolute=5.0,
):
    """Find local maxima in magnitude response.

    Args:
        magnitude: 2D array of response magnitudes
        min_distance: Minimum distance between peaks in pixels
        threshold_relative: Relative threshold (fraction of max)
        threshold_absolute: Absolute threshold value

    Returns:
        list of (x, y, strength) tuples
    """
    local_max = maximum_filter(magnitude, size=min_distance)
    is_peak = magnitude == local_max

    global_max = np.max(magnitude)
    threshold_abs = global_max * threshold_relative

    is_peak = is_peak & (magnitude >= threshold_abs)
    is_peak = is_peak & (magnitude >= threshold_absolute)

    peaks_y, peaks_x = np.where(is_peak)
    strengths = magnitude[peaks_y, peaks_x]

    return [(x, y, s) for x, y, s in zip(peaks_x, peaks_y, strengths)]


def find_marker_peaks_with_phase(
    magnitude,
    phase,
    min_distance=30,
    threshold_relative=0.5,
    threshold_absolute=5.0,
    debug_strengths=False,
    use_subpixel=True,
):
    """Find local maxima in magnitude response and return with phase information.

    Args:
        magnitude: 2D array of response magnitudes
        phase: 2D array of phase angles in degrees
        min_distance: Minimum distance between peaks in pixels
        threshold_relative: Relative threshold (fraction of max)
        threshold_absolute: Absolute hard floor — peaks below this strength are
            always rejected, regardless of the relative threshold. Raise this
            value to discard weak responses (e.g. random room texture that
            happens to have some n-fold symmetry). A real marker typically
            produces a response an order of magnitude above the noise floor.
        debug_strengths: If True, print the top-10 peak strengths for the frame
            (useful for choosing a good threshold_absolute value).
        use_subpixel: If True, refine peak locations to sub-pixel accuracy

    Returns:
        list of (x, y, strength, phase_deg) tuples where phase_deg is the rotation angle
    """
    local_max = maximum_filter(magnitude, size=min_distance)
    is_peak = magnitude == local_max

    global_max = np.max(magnitude)
    threshold_abs = global_max * threshold_relative

    # Apply relative threshold first, then the hard absolute floor.
    # threshold_absolute is the key lever for rejecting false positives:
    # anything below it is discarded unconditionally.
    is_peak = is_peak & (magnitude >= threshold_abs)
    is_peak = is_peak & (magnitude >= threshold_absolute)

    peaks_y, peaks_x = np.where(is_peak)
    strengths = magnitude[peaks_y, peaks_x]
    phases = phase[peaks_y, peaks_x]

    # Refine to sub-pixel accuracy
    if use_subpixel:
        refined_peaks = []
        for py, px, s, ph in zip(peaks_y, peaks_x, strengths, phases):
            refined_x, refined_y = _refine_peak_location_subpixel(magnitude, py, px, window_size=3)
            refined_peaks.append((refined_x, refined_y, s, ph))
        return refined_peaks
    
    if debug_strengths:
        all_local_max = maximum_filter(magnitude, size=min_distance)
        all_peak_mask = magnitude == all_local_max
        all_strengths = sorted(magnitude[all_peak_mask], reverse=True)[:10]
        print(f"  top-10 local-max strengths: {[f'{s:.1f}' for s in all_strengths]}")
        print(f"  frame max={global_max:.1f}, rel_floor={threshold_abs:.1f}, abs_floor={threshold_absolute:.1f}")

    return [(x, y, s, p) for x, y, s, p in zip(peaks_x, peaks_y, strengths, phases)]


def compute_magnitude_response(grayscale, tracker):
    """Compute N-fold symmetry magnitude response.

    Args:
        grayscale: Grayscale image
        tracker: MarkerTracker instance with convolution kernels

    Returns:
        magnitude: 2D array of response magnitudes
    """
    frame_real = cv2.filter2D(grayscale, cv2.CV_32F, tracker.mat_real)
    frame_imag = cv2.filter2D(grayscale, cv2.CV_32F, tracker.mat_imag)

    frame_real_squared = cv2.multiply(frame_real, frame_real, dtype=cv2.CV_32F)
    frame_imag_squared = cv2.multiply(frame_imag, frame_imag, dtype=cv2.CV_32F)

    magnitude = cv2.add(frame_real_squared, frame_imag_squared, dtype=cv2.CV_32F)
    magnitude = np.sqrt(magnitude)

    return magnitude


def compute_magnitude_and_phase_response(grayscale, tracker):
    """Compute N-fold symmetry magnitude and phase response.

    Args:
        grayscale: Grayscale image
        tracker: MarkerTracker instance with convolution kernels

    Returns:
        tuple: (magnitude, phase) where:
            - magnitude: 2D array of response magnitudes
            - phase: 2D array of phase angles in degrees (0-360)
    """
    frame_real = cv2.filter2D(grayscale, cv2.CV_32F, tracker.mat_real)
    frame_imag = cv2.filter2D(grayscale, cv2.CV_32F, tracker.mat_imag)

    # Compute magnitude
    frame_real_squared = cv2.multiply(frame_real, frame_real, dtype=cv2.CV_32F)
    frame_imag_squared = cv2.multiply(frame_imag, frame_imag, dtype=cv2.CV_32F)
    magnitude = cv2.add(frame_real_squared, frame_imag_squared, dtype=cv2.CV_32F)
    magnitude = np.sqrt(magnitude)

    # Compute phase (in radians, then convert to degrees)
    # For n-fold symmetry, the phase indicates the rotation angle
    phase_radians = np.arctan2(frame_imag, frame_real)
    
    # Convert to degrees and normalize to 0-360 range
    # For n-fold markers, divide by n to get actual rotation angle
    phase_degrees = np.degrees(phase_radians) / tracker.order
    
    # Normalize to 0-360 range
    phase_degrees = phase_degrees % 360

    return magnitude, phase_degrees


def undistort_frame(frame, camera_matrix, dist_coeffs, new_camera_matrix=None):
    """Undistort frame using camera calibration.

    Args:
        frame: Input BGR frame
        camera_matrix: 3x3 camera matrix
        dist_coeffs: Distortion coefficients
        new_camera_matrix: Optional new camera matrix

    Returns:
        Undistorted frame
    """
    return cv2.undistort(frame, camera_matrix, dist_coeffs, None, new_camera_matrix)


def get_optimal_camera_matrix(camera_matrix, dist_coeffs, image_size):
    """Compute optimal new camera matrix for undistortion.

    Args:
        camera_matrix: 3x3 camera matrix
        dist_coeffs: Distortion coefficients
        image_size: (width, height) tuple

    Returns:
        tuple: (new_camera_matrix, roi)
    """
    return cv2.getOptimalNewCameraMatrix(
        camera_matrix, dist_coeffs, image_size, 1, image_size
    )

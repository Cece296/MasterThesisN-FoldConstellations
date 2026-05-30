"""Direct Hungarian algorithm constellation detection - rotation & tilt invariant."""

import numpy as np
from scipy.optimize import linear_sum_assignment
from itertools import combinations
from typing import List, Tuple, Optional, Dict

# Configuration definitions: positions are relative offsets (dx, dy) in mm from
# the first marker (the reference at (0, 0)).
# Phase is stored as metadata but NOT used for matching.
# Updated with large marker configurations (50mm diameter) from generate_multi_configuration_*.py
CONSTELLATION_CONFIGS = {
    1: {
        "name": "Config 1: Asymmetric Scattered (5 markers)",
        "marker_count": 5,
        "phase": 0,  # metadata only
        "positions_mm": [
            (0, 0),        # reference: (35, 45) -> (0, 0)
            (105, 10),     # (140, 55) -> (105, 10)
            (30, 95),      # (65, 140) -> (30, 95)
            (110, 115),    # (145, 160) -> (110, 115)
            (5, 190),      # (40, 235) -> (5, 190)
        ],
    },
    2: {
        "name": "Config 2: Asymmetric Staggered (6 markers)",
        "marker_count": 6,
        "phase": 9,  # metadata only
        "positions_mm": [
            (0, 0),        # reference: (30, 45) -> (0, 0)
            (60, 0),       # (90, 45) -> (60, 0)
            (115, 15),     # (145, 60) -> (115, 15)
            (25, 100),     # (55, 145) -> (25, 100)
            (100, 115),    # (130, 160) -> (100, 115)
            (50, 190),     # (80, 235) -> (50, 190)
        ],
    },
    3: {
        "name": "Config 3: Asymmetric Hexagon + Center (7 markers)",
        "marker_count": 7,
        "phase": 18,  # metadata only
        "positions_mm": [
            (0, 0),        # reference: (60, 45) -> (0, 0)
            (70, 40),      # (130, 85) -> (70, 40)
            (85, 115),     # (145, 160) -> (85, 115)
            (40, 175),     # (100, 220) -> (40, 175)
            (-20, 175),    # (40, 220) -> (-20, 175)
            (-35, 115),    # (25, 160) -> (-35, 115)
            (27, 85),      # (87, 130) -> (27, 85)
        ],
    },
    4: {
        "name": "Config 4: Asymmetric Skewed Loop (6 markers)",
        "marker_count": 6,
        "phase": 27,  # metadata only
        "positions_mm": [
            (0, 0),        # reference: (35, 55) -> (0, 0)
            (85, -15),     # (120, 40) -> (85, -15)
            (115, 60),     # (150, 115) -> (115, 60)
            (75, 135),     # (110, 190) -> (75, 135)
            (5, 155),      # (40, 210) -> (5, 155)
            (-15, 75),     # (20, 130) -> (-15, 75)
        ],
    },
    5: {
        "name": "Config 5: Asymmetric Offset Loop + Center (7 markers)",
        "marker_count": 7,
        "phase": 36,  # metadata only
        "positions_mm": [
            (0, 0),        # reference: (80, 40) -> (0, 0)
            (65, 35),      # (145, 75) -> (65, 35)
            (70, 115),     # (150, 155) -> (70, 115)
            (25, 190),     # (105, 230) -> (25, 190)
            (-45, 180),    # (35, 220) -> (-45, 180)
            (-60, 105),    # (20, 145) -> (-60, 105)
            (-5, 85),      # (75, 125) -> (-5, 85)
        ],
    },
}


def group_markers_by_phase(
    markers: List[Tuple[float, float, float, float]],
    phase_tolerance: float = 7.0,
    n_fold: int = 5,
) -> List[List[Tuple[float, float, float, float]]]:
    """
    Group markers that share the same detected phase angle.

    Instead of matching against a fixed expected phase, markers are clustered
    by their measured phase. Markers within phase_tolerance of each other
    (accounting for n-fold symmetry) are put in the same group.

    Args:
        markers: List of (x, y, strength, phase) tuples
        phase_tolerance: Max phase difference (degrees) to be in the same group
        n_fold: Fold order (5 for 5-fold markers), defines symmetry period

    Returns:
        List of groups, each group is a list of markers with similar phase
    """
    if not markers:
        return []

    symmetry_period = 360.0 / n_fold  # e.g. 72 degrees for 5-fold

    def phase_diff(a: float, b: float) -> float:
        d = (a - b) % symmetry_period
        if d > symmetry_period / 2:
            d -= symmetry_period
        return abs(d)

    groups: List[List[Tuple[float, float, float, float]]] = []
    group_mean_phases: List[float] = []

    for marker in markers:
        phase = marker[3]
        best_group = -1
        best_diff = float('inf')

        for g_idx, mean_phase in enumerate(group_mean_phases):
            diff = phase_diff(phase, mean_phase)
            if diff < phase_tolerance and diff < best_diff:
                best_diff = diff
                best_group = g_idx

        if best_group >= 0:
            groups[best_group].append(marker)
            phases_in_group = [m[3] % symmetry_period for m in groups[best_group]]
            group_mean_phases[best_group] = float(np.mean(phases_in_group))
        else:
            groups.append([marker])
            group_mean_phases.append(phase % symmetry_period)

    return groups


def _pairwise_distances(positions: np.ndarray) -> np.ndarray:
    """Return sorted array of all pairwise distances between positions."""
    dists = []
    for i, j in combinations(range(len(positions)), 2):
        dists.append(float(np.linalg.norm(positions[i] - positions[j])))
    return np.array(sorted(dists))


def _pairwise_distance_matrix(positions: np.ndarray) -> np.ndarray:
    """Return full pairwise distance matrix (not sorted, all pairs)."""
    n = len(positions)
    matrix = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            if i != j:
                matrix[i, j] = float(np.linalg.norm(positions[i] - positions[j]))
    return matrix


def _template_distances_mm(config_id: int) -> np.ndarray:
    """Pre-compute sorted pairwise distances (mm) for a template."""
    pts = np.array(CONSTELLATION_CONFIGS[config_id]["positions_mm"], dtype=float)
    return _pairwise_distances(pts)


def _estimate_scale_from_pairwise_ratios(
    detected_px: np.ndarray,
    template_pts_mm: np.ndarray,
    min_distance_threshold: float = 5.0,
) -> float:
    """
    Estimate scale (px/mm) from pairwise distances using robust magnitude-matching.
    
    Algorithm (robust to perspective foreshortening):
    1. Compute all pairwise distances for detected markers (px) and template (mm)
    2. For each detected pairwise distance d_px:
       - Find the template distance d_mm that is CLOSEST in magnitude
       - Use normalized comparison to avoid scale bias in the search
       - Compute ratio: d_px / d_mm
    3. Use median of all ratios (robust to outliers from foreshortening)
    4. Convert detected positions to mm using scale estimate
    
    Args:
        detected_px: N×2 array of detected marker positions (pixels)
        template_pts_mm: M×2 array of template positions (mm), may have M != N
        min_distance_threshold: Ignore pairs with distance < this (mm) for robustness
    
    Returns:
        Scale factor (px/mm), or 1.0 if estimation fails
    """
    if len(detected_px) < 2 or len(template_pts_mm) < 2:
        return 1.0
    
    # Use only the minimum number of markers for comparison
    n_compare = min(len(detected_px), len(template_pts_mm))
    
    # Build pairwise distance arrays for the subset (sorted, to enable search)
    det_subset = detected_px[:n_compare]
    template_subset = template_pts_mm[:n_compare]
    
    det_dists_sorted = _pairwise_distances(det_subset)  # sorted array in px
    template_dists_sorted = _pairwise_distances(template_subset)  # sorted array in mm
    
    if len(det_dists_sorted) == 0 or len(template_dists_sorted) == 0:
        return 1.0
    
    # For each detected pairwise distance, find the closest template distance by magnitude
    # using normalized comparison (avoids scale bias in the search itself)
    ratios = []
    
    for d_dist in det_dists_sorted:
        # Skip tiny detected distances (noise)
        if d_dist < 1.0:
            continue
        
        # Normalize both by their respective medians to make comparison unbiased
        # This allows finding the best magnitude match despite unknown scale
        det_median = float(np.median(det_dists_sorted))
        template_median = float(np.median(template_dists_sorted))
        
        if det_median <= 0 or template_median <= 0:
            continue
        
        det_norm = d_dist / det_median  # normalized detected distance
        
        # Find the template distance closest in magnitude (normalized space)
        template_norm = template_dists_sorted / template_median
        closest_idx = int(np.argmin(np.abs(template_norm - det_norm)))
        closest_template_d = template_dists_sorted[closest_idx]
        
        # Skip very small template distances (less reliable for scale)
        if closest_template_d < min_distance_threshold:
            continue
        
        # Compute the ratio for this pair
        ratio = d_dist / closest_template_d
        ratios.append(ratio)
    
    if not ratios:
        return 1.0
    
    # Robust scale: median of all ratios (handles outliers from foreshortening)
    scale = float(np.median(ratios))
    return max(0.1, scale)  # Ensure reasonable bounds


# ─────────────────────────────────────────────────────────────────────────
# No longer caching template distances - now using robust pairwise scaling


def match_group_to_config(
    group: List[Tuple[float, float, float, float]],
    config_id: int,
    position_tolerance_mm: float = 15.0,
    min_matches: Optional[int] = None,
) -> Optional[Dict]:
    """
    Match phase-grouped markers to constellation template using ROTATION-INVARIANT PAIRWISE DISTANCE.
    
    ═══════════════════════════════════════════════════════════════════════════
    CORE PRINCIPLE: All matching is based on PAIRWISE DISTANCES between markers
    ═══════════════════════════════════════════════════════════════════════════
    
    Why pairwise distance is rotation-invariant:
    - Pairwise distance d(i,j) = ||pos_i - pos_j|| is UNAFFECTED by rotation
    - Works in any orientation/tilt (drone tilt, paper rotation, etc.)
    - Robust to perspective if using median scaling
    
    Algorithm:
    1. SCALE ESTIMATION (Rotation-Invariant):
       - Compute all pairwise distances (both detected and template)
       - For each detected distance, find closest template distance
       - Scale = median(detected_dist / template_dist)
       - Robust because median ignores perspective-induced outliers
       
    2. CONVERT TO MM using estimated scale
    
    3. ANCHOR SEARCH + GREEDY ASSIGNMENT:
       - Try every (detected_marker, template_slot) pair as anchor
       - For each anchor, assign remaining markers greedily
       - Each assignment uses: pairwise distance fit with existing markers
       - Scoring: RMS error of pairwise distance residuals
       
    4. FILTER BY DISTANCE FIT:
       - Keep only assignments where pairwise RMS < position_tolerance_mm
       - This ensures geometric consistency across the constellation
       
    5. RETURN BEST FIT:
       - Confidence = 50% coverage + 50% distance fit quality
       - Coverage = num_matched / expected_count
       - Distance fit = 1 - (avg_error / tolerance)
    
    Args:
        group: Single phase group (list of markers as (x, y, strength, phase) tuples)
        config_id: Which template to match against
        position_tolerance_mm: Distance tolerance for pairwise fit (mm)
        min_matches: Minimum matches required (default: expected_count)
        
    Returns:
        Dict with: config_id, matched_markers, scale, avg_error_mm, confidence
        Or None if no valid match found
    """
    if config_id not in CONSTELLATION_CONFIGS:
        return None

    config = CONSTELLATION_CONFIGS[config_id]
    template_pts = np.array(config["positions_mm"], dtype=float)
    expected_count = config["marker_count"]

    min_matches_int: int = expected_count if min_matches is None else int(min_matches)
    if len(group) < min_matches_int:
        return None

    det_px = np.array([[m[0], m[1]] for m in group], dtype=float)

    # ── Scale: Robust pairwise distance-based estimation ────────────────────
    # Use median of all (detected_pairwise_distance / template_pairwise_distance)
    # ratios for robust scale estimation. Ignores pairs < 5mm to avoid noise.
    scale = _estimate_scale_from_pairwise_ratios(det_px, template_pts)
    if scale <= 0:
        return None

    det_mm = det_px / scale  # convert detected positions to mm

    # ── Greedy best-subset assignment ────────────────────────────────────────
    # Try every detected marker as the "anchor" (maps to each template point).
    # For each anchor, place other detected markers at the expected template
    # offsets (rotation-invariant: use only distances, accept any rotation).
    # The fit score is computed purely from pairwise distance residuals.

    best_match = None
    best_confidence = -1.0

    # Build all pairwise distances of template (matrix form)
    n_t = len(template_pts)
    tdist_mat = np.zeros((n_t, n_t))
    for i in range(n_t):
        for j in range(n_t):
            tdist_mat[i, j] = float(np.linalg.norm(template_pts[i] - template_pts[j]))

    n_d = len(det_mm)
    # Detected pairwise distance matrix
    ddist_mat = np.zeros((n_d, n_d))
    for i in range(n_d):
        for j in range(n_d):
            ddist_mat[i, j] = float(np.linalg.norm(det_mm[i] - det_mm[j]))

    # Exhaustive assignment: try every (detected_marker, template_slot) pair as
    # the anchor. For each anchor pairing, greedily assign remaining markers.
    # This ensures we find the correct template mapping even when the
    # "natural" anchor (det[0] → template[0]) is wrong.
    assignment_gate = position_tolerance_mm * 3.0

    for anchor_det in range(n_d):
        for anchor_t in range(n_t):
            assignment = {anchor_t: anchor_det}   # template_idx → det_idx

            # Fill remaining template slots greedily
            for t_idx in range(n_t):
                if t_idx in assignment:
                    continue
                best_det = -1
                best_err = float('inf')

                for d_idx in range(n_d):
                    if d_idx in assignment.values():
                        continue
                    err = 0.0
                    count = 0
                    for t_prev, d_prev in assignment.items():
                        expected = tdist_mat[t_idx, t_prev]
                        actual   = ddist_mat[d_idx, d_prev]
                        err += (actual - expected) ** 2
                        count += 1
                    if count == 0:
                        continue
                    rms = (err / count) ** 0.5
                    if rms < best_err:
                        best_err = rms
                        best_det = d_idx

                if best_det >= 0 and best_err < assignment_gate:
                    assignment[t_idx] = best_det

            # Keep only markers within strict tolerance
            errors = []
            accepted: Dict[int, int] = {}
            for t_idx in sorted(assignment):
                d_idx = assignment[t_idx]
                if len(accepted) == 0:
                    accepted[t_idx] = d_idx  # anchor always starts accepted
                    continue
                err = 0.0
                count = 0
                for t_prev, d_prev in accepted.items():
                    err += (ddist_mat[d_idx, d_prev] - tdist_mat[t_idx, t_prev]) ** 2
                    count += 1
                rms = (err / count) ** 0.5 if count else 0.0
                if rms < position_tolerance_mm:
                    accepted[t_idx] = d_idx
                    errors.append(rms)

            num_matched = len(accepted)
            if num_matched < min_matches_int:
                continue

            avg_error = float(np.mean(errors)) if errors else 0.0
            coverage  = num_matched / expected_count
            position_score = max(0.0, 1.0 - avg_error / position_tolerance_mm)
            confidence = 0.5 * coverage + 0.5 * position_score

            if confidence > best_confidence:
                best_confidence = confidence
                matched_template_indices = sorted(accepted)
                matched_detection_indices = [accepted[t] for t in matched_template_indices]
                matched_markers = [group[d] for d in matched_detection_indices]
                ref_marker = group[matched_detection_indices[0]]
                best_match = {
                    "config_id": config_id,
                    "matched_markers": matched_markers,
                    "matched_template_indices": matched_template_indices,
                    "matched_detection_indices": matched_detection_indices,
                    "reference_marker": ref_marker,
                    "scale": scale,
                    "position_errors_mm": errors,
                    "avg_error_mm": avg_error,
                    "coverage": coverage,
                    "confidence": confidence,
                }

    return best_match


def match_group_to_all_templates(
    group: List[Tuple[float, float, float, float]],
    constellation_ids: Tuple[int, ...] = (1, 2, 3, 4, 5),
    position_tolerance_mm: float = 15.0,
) -> List[Dict]:
    """
    Match a single phase group INDEPENDENTLY to ALL templates.
    
    This is the core matching operation that:
    1. Uses rotation-invariant pairwise distance for each config match
    2. Returns candidates (not just the best)
    3. Allow caller to rank and filter by confidence threshold
    
    Args:
        group: Single phase group (list of detected markers as (x, y, strength, phase) tuples)
        constellation_ids: Which config IDs to try
        position_tolerance_mm: Distance tolerance for pairwise fit
        
    Returns:
        List of match candidates, sorted by confidence descending.
        Each match dict has: config_id, confidence, matched_markers, scale, etc.
    """
    candidates: List[Dict] = []
    
    for config_id in constellation_ids:
        if config_id not in CONSTELLATION_CONFIGS:
            continue
        
        # Try matching this phase group to this template using rotation-invariant pairwise distance
        config = CONSTELLATION_CONFIGS[config_id]
        expected_count = config["marker_count"]
        
        # Try with min_matches = expected_count (require all markers)
        match = match_group_to_config(
            group,
            config_id,
            position_tolerance_mm=position_tolerance_mm,
            min_matches=expected_count,
        )
        
        if match:
            candidates.append(match)
    
    # Sort by confidence descending
    candidates.sort(key=lambda m: -m["confidence"])
    return candidates


def identify_constellation_phase_based(
    markers: List[Tuple[float, float, float, float]],
    constellation_ids: Tuple[int, ...] = (1, 2, 3, 4, 5),
    phase_tolerance: float = 7.0,
    position_tolerance_mm: float = 15.0,
    min_confidence: float = 0.6,
    n_fold: int = 5,
) -> Tuple[Optional[int], Optional[Dict]]:
    """
    Identify which constellation the detected markers belong to.

    Workflow:
    1. Group markers by shared phase angle
    2. For each phase group, match independently against ALL templates using rotation-invariant pairwise distance
    3. Return the single best match above min_confidence
    
    This returns ONE constellation (the best single match).
    See identify_all_constellations_phase_based() to detect multiple constellations in one frame.

    Args:
        markers: List of detected markers (x, y, strength, phase)
        constellation_ids: Which template configs to try
        phase_tolerance: Angle tolerance for grouping (degrees)
        position_tolerance_mm: Distance tolerance for pairwise fit (mm)
        min_confidence: Minimum confidence to accept match [0, 1]
        n_fold: Fold symmetry (e.g., 5 for 5-fold)
        
    Returns:
        Tuple of (config_id, match_dict) or (None, None) if no match above threshold
    """
    results = identify_all_constellations_phase_based(
        markers,
        constellation_ids=constellation_ids,
        phase_tolerance=phase_tolerance,
        position_tolerance_mm=position_tolerance_mm,
        min_confidence=min_confidence,
        n_fold=n_fold,
    )
    if results:
        best = max(results, key=lambda m: m["confidence"])
        return best["config_id"], best
    return None, None


def identify_all_constellations_phase_based(
    markers: List[Tuple[float, float, float, float]],
    constellation_ids: Tuple[int, ...] = (1, 2, 3, 4, 5),
    phase_tolerance: float = 7.0,
    position_tolerance_mm: float = 15.0,
    min_confidence: float = 0.6,
    n_fold: int = 5,
) -> List[Dict]:
    """
    Detect ALL constellations present in a single frame using rotation-invariant pairwise distance matching.
    
    Explicit Workflow:
    ─────────────────────────────────────────────────────────────────────────
    1. GROUP MARKERS BY PHASE
       - Cluster markers by detected rotation angle (phase)
       - Each group likely represents one constellation with same rotation
       
    2. FOR EACH PHASE GROUP (INDEPENDENT):
       - Match group against ALL templates using rotation-invariant pairwise distance
       - Return all candidates with confidence scores (not just the best)
       - Candidates are ranked: highest confidence first
       
    3. SELECT BY CONFIDENCE THRESHOLD:
       - Keep only matches with confidence >= min_confidence
       - Prevent config reuse (each template ID can match at most once per frame)
       - Return results sorted by confidence
    ─────────────────────────────────────────────────────────────────────────

    Why this is robust to tilt and rotation:
    - Uses only pairwise DISTANCES (not absolute positions or phase values)
    - Scale estimated from median distance ratios (robust to perspective)
    - Greedy pairwise-distance-based assignment (works in any rotation)

    Args:
        markers: List of detected markers (x, y, strength, phase)
        constellation_ids: Which configs to try matching
        phase_tolerance: Angle tolerance for grouping (degrees)
        position_tolerance_mm: Distance tolerance for pairwise fit (mm)
        min_confidence: Minimum confidence to accept match [0, 1]
        n_fold: Fold symmetry order (e.g., 5 for 5-fold markers)

    Returns:
        List of confirmed matches, sorted by confidence (highest first)
    """
    if len(markers) < 3:
        return []

    # ───────────────────────────────────────────────────────────────────────
    # STEP 1: Group Markers by Phase
    # ───────────────────────────────────────────────────────────────────────
    groups = group_markers_by_phase(markers, phase_tolerance=phase_tolerance, n_fold=n_fold)

    # Compute mean phase for each group (metadata for debugging/reporting)
    symmetry_period = 360.0 / n_fold
    group_mean_phases = [
        float(np.mean([m[3] % symmetry_period for m in g])) for g in groups
    ]

    results: List[Dict] = []
    used_config_ids: set = set()

    # ───────────────────────────────────────────────────────────────────────
    # STEP 2: For Each Phase Group, Match Independently to All Templates
    # ───────────────────────────────────────────────────────────────────────
    for g_idx, group in enumerate(groups):
        group_phase = group_mean_phases[g_idx]
        
        # Get all candidates for this phase group (matched to all available templates)
        # They are already sorted by confidence descending
        candidates = match_group_to_all_templates(
            group,
            constellation_ids=constellation_ids,
            position_tolerance_mm=position_tolerance_mm,
        )
        
        # ───────────────────────────────────────────────────────────────────
        # STEP 3: Select Best Candidate Above Confidence Threshold
        # ───────────────────────────────────────────────────────────────────
        for candidate in candidates:
            config_id = candidate["config_id"]
            confidence = candidate["confidence"]
            
            # Skip if config already used, or confidence too low
            if config_id in used_config_ids or confidence < min_confidence:
                continue
            
            # Accept this match
            candidate["group_index"] = g_idx
            candidate["group_mean_phase"] = round(group_phase, 2)
            results.append(candidate)
            used_config_ids.add(config_id)
            break  # Take the best candidate for this group (already ranked)

    # Final sort by confidence (highest first)
    results.sort(key=lambda m: -m["confidence"])
    
    return results

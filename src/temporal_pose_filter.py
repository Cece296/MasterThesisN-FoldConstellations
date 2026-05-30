#!/usr/bin/env python3
"""
Temporal filtering wrapper for constellation pose estimation.
Filters out frame-to-frame position jumps that indicate configuration switches.
"""

import numpy as np
from collections import deque
from typing import Optional, Dict, List, Tuple


class TemporalPoseFilter:
    """
    Filter poses using temporal consistency to remove configuration-switching errors.
    
    When the detector incorrectly switches between configurations, the estimated
    position jumps 300-500mm. This filter rejects such frames, keeping only
    temporally consistent poses.
    """
    
    def __init__(self, threshold_mm: float = 300.0, buffer_size: int = 5):
        """
        Initialize temporal pose filter.
        
        Args:
            threshold_mm: Reject poses with frame-to-frame delta > threshold (mm)
            buffer_size: Number of recent poses to keep (for smoothing, optional)
        """
        self.threshold_mm = threshold_mm
        self.buffer_size = buffer_size
        self.pose_buffer = deque(maxlen=buffer_size)
        self.last_valid_pose = None
        self.stats = {
            'total_frames': 0,
            'accepted_frames': 0,
            'rejected_frames': 0,
            'rejection_reasons': {}
        }
    
    def filter(self, pose: Optional[Dict]) -> Tuple[Optional[Dict], str]:
        """
        Filter a single pose based on temporal consistency.
        
        Args:
            pose: Pose dict with 'tvec' key (3D translation vector)
                  or None if pose estimation failed
        
        Returns:
            Tuple of (filtered_pose, reason)
            - filtered_pose: The pose if accepted, None if rejected
            - reason: "accepted", "no_pose", "first_frame", "jumps_too_large", etc.
        """
        self.stats['total_frames'] += 1
        
        # Handle missing pose
        if pose is None:
            self.stats['rejected_frames'] += 1
            return None, "no_pose"
        
        # First frame always accepted
        if self.last_valid_pose is None:
            self.pose_buffer.append(pose)
            self.last_valid_pose = pose['tvec'].copy()
            self.stats['accepted_frames'] += 1
            return pose, "first_frame"
        
        # Check temporal consistency
        curr_tvec = pose['tvec'].flatten()
        last_tvec = self.last_valid_pose.flatten()
        delta = float(np.linalg.norm(curr_tvec - last_tvec))
        
        if delta > self.threshold_mm:
            # Rejected due to large jump
            self.stats['rejected_frames'] += 1
            reason = f"jumps_too_large_{delta:.0f}mm"
            if reason not in self.stats['rejection_reasons']:
                self.stats['rejection_reasons'][reason] = 0
            self.stats['rejection_reasons'][reason] += 1
            return None, reason
        
        # Accepted
        self.pose_buffer.append(pose)
        self.last_valid_pose = curr_tvec.copy()
        self.stats['accepted_frames'] += 1
        return pose, f"accepted_{delta:.1f}mm"
    
    def reset(self):
        """Reset filter state for new video."""
        self.pose_buffer.clear()
        self.last_valid_pose = None
        self.stats = {
            'total_frames': 0,
            'accepted_frames': 0,
            'rejected_frames': 0,
            'rejection_reasons': {}
        }
    
    def get_stats(self) -> Dict:
        """Get filtering statistics."""
        stats = self.stats.copy()
        stats['acceptance_rate'] = (
            100 * stats['accepted_frames'] / max(stats['total_frames'], 1)
        )
        stats['rejection_rate'] = (
            100 * stats['rejected_frames'] / max(stats['total_frames'], 1)
        )
        return stats
    
    def print_stats(self):
        """Print filtering statistics."""
        stats = self.get_stats()
        print()
        print("=" * 70)
        print("TEMPORAL FILTERING STATISTICS")
        print("=" * 70)
        print(f"Threshold: {self.threshold_mm:.0f} mm")
        print(f"Total frames: {stats['total_frames']}")
        print(f"Accepted: {stats['accepted_frames']} ({stats['acceptance_rate']:.1f}%)")
        print(f"Rejected: {stats['rejected_frames']} ({stats['rejection_rate']:.1f}%)")
        
        if stats['rejection_reasons']:
            print()
            print("Rejection reasons:")
            for reason, count in sorted(stats['rejection_reasons'].items()):
                print(f"  {reason}: {count} frames")


class TemporalPoseAnalyzer:
    """
    Analyze motion statistics from filtered vs unfiltered poses.
    """
    
    @staticmethod
    def compute_statistics(poses: List[Optional[Dict]]) -> Optional[Dict]:
        """
        Compute motion statistics from pose list.
        
        Args:
            poses: List of poses (with None for rejected frames)
        
        Returns:
            Dict with statistics, or None if insufficient valid poses
        """
        valid_poses = [p for p in poses if p is not None]
        
        if len(valid_poses) < 2:
            return None
        
        positions = np.array([p['tvec'].flatten() for p in valid_poses])
        
        # Compute frame-to-frame deltas
        deltas = np.linalg.norm(np.diff(positions, axis=0), axis=1)
        
        stats = {
            'n_frames': len(valid_poses),
            'mean_delta': float(np.mean(deltas)),
            'std_delta': float(np.std(deltas)),
            'median_delta': float(np.median(deltas)),
            'min_delta': float(np.min(deltas)),
            'max_delta': float(np.max(deltas)),
            'p95_delta': float(np.percentile(deltas, 95)),
            'p75_delta': float(np.percentile(deltas, 75)),
        }
        return stats
    
    @staticmethod
    def print_comparison(stats_unfiltered: Dict, stats_filtered: Dict, threshold: float):
        """
        Print before/after comparison.
        
        Args:
            stats_unfiltered: Stats from unfiltered poses
            stats_filtered: Stats from filtered poses
            threshold: The threshold used for filtering (mm)
        """
        print()
        print("=" * 70)
        print("MOTION STABILITY COMPARISON")
        print("=" * 70)
        print()
        
        print("UNFILTERED:")
        print("-" * 70)
        print(f"  Valid poses: {stats_unfiltered['n_frames']}")
        print(f"  Mean Δ:      {stats_unfiltered['mean_delta']:>8.1f} mm")
        print(f"  Std dev:     {stats_unfiltered['std_delta']:>8.1f} mm")
        print(f"  Median:      {stats_unfiltered['median_delta']:>8.1f} mm")
        print(f"  P75:         {stats_unfiltered['p75_delta']:>8.1f} mm")
        print(f"  P95:         {stats_unfiltered['p95_delta']:>8.1f} mm")
        print(f"  Max:         {stats_unfiltered['max_delta']:>8.1f} mm")
        
        print()
        print(f"FILTERED (threshold={threshold:.0f}mm):")
        print("-" * 70)
        print(f"  Valid poses: {stats_filtered['n_frames']}")
        print(f"  Mean Δ:      {stats_filtered['mean_delta']:>8.1f} mm")
        print(f"  Std dev:     {stats_filtered['std_delta']:>8.1f} mm")
        print(f"  Median:      {stats_filtered['median_delta']:>8.1f} mm")
        print(f"  P75:         {stats_filtered['p75_delta']:>8.1f} mm")
        print(f"  P95:         {stats_filtered['p95_delta']:>8.1f} mm")
        print(f"  Max:         {stats_filtered['max_delta']:>8.1f} mm")
        
        print()
        print("IMPROVEMENT:")
        print("-" * 70)
        mean_improve = 100 * (stats_unfiltered['mean_delta'] - stats_filtered['mean_delta']) / max(stats_unfiltered['mean_delta'], 0.001)
        std_improve = 100 * (stats_unfiltered['std_delta'] - stats_filtered['std_delta']) / max(stats_unfiltered['std_delta'], 0.001)
        max_improve = 100 * (stats_unfiltered['max_delta'] - stats_filtered['max_delta']) / max(stats_unfiltered['max_delta'], 0.001)
        
        print(f"  Mean Δ reduction:  {mean_improve:>6.1f}%")
        print(f"  Std dev reduction: {std_improve:>6.1f}%")
        print(f"  Max Δ reduction:   {max_improve:>6.1f}%")
        print()

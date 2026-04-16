"""
motion_analyzer.py – Frame-to-frame motion analysis.

Uses frame differencing to compute a motion score per second window.
High motion → scene is active (talk, action).
Low motion → static/holding screen or dead air.
"""

import numpy as np
from .visual_analyzer import compute_frame_diff


def compute_motion_scores(frames_with_ts: list[dict]) -> list[dict]:
    """
    Compute per-adjacent-pair motion score.
    Returns list of {timestamp_seconds, motion_score}.
    """
    scores = []
    for i in range(1, len(frames_with_ts)):
        f1 = frames_with_ts[i - 1]["frame"]
        f2 = frames_with_ts[i]["frame"]
        ts = frames_with_ts[i]["timestamp_seconds"]
        diff = compute_frame_diff(f1, f2)
        scores.append({"timestamp_seconds": ts, "motion_score": diff})
    return scores


def analyze_motion_segment(
    motion_scores: list[dict],
    start_sec: float,
    end_sec: float,
) -> dict:
    """Aggregate motion scores for a segment [start_sec, end_sec)."""
    seg_scores = [
        m["motion_score"]
        for m in motion_scores
        if start_sec <= m["timestamp_seconds"] < end_sec
    ]

    if not seg_scores:
        return {
            "mean_motion": 0.0,
            "max_motion": 0.0,
            "is_low_motion": True,
            "has_scene_cut": False,
        }

    arr = np.array(seg_scores)
    mean_m = float(np.mean(arr))
    max_m = float(np.max(arr))

    # A sudden spike (>3x mean) suggests a cut/transition
    has_cut = bool(max_m > 3 * mean_m and max_m > 20)

    return {
        "mean_motion": mean_m,
        "max_motion": max_m,
        "is_low_motion": mean_m < 5.0,
        "has_scene_cut": has_cut,
    }

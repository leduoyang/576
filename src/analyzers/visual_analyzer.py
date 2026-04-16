"""
visual_analyzer.py – Per-frame visual feature extraction.

Features extracted:
- Mean brightness (grayscale mean)
- Color histogram (HSV hue histogram)
- Color variance (how uniform the frame is)
- Black/near-black frame detection (fades, dead air)
- Static card / holding screen detection
"""

from typing import Optional

import cv2
import numpy as np


def compute_brightness(frame_bgr: np.ndarray) -> float:
    """Mean brightness [0..255] of a BGR frame."""
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    return float(np.mean(gray))


def compute_color_variance(frame_bgr: np.ndarray) -> float:
    """
    Color variance (std of hue channel in HSV).
    Low variance → solid color / title card / black frame.
    """
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    return float(np.std(hsv[:, :, 0]))  # hue std


def compute_hue_histogram(frame_bgr: np.ndarray, bins: int = 16) -> np.ndarray:
    """Compute normalized hue histogram from HSV frame."""
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0], None, [bins], [0, 180])
    hist = hist.flatten()
    total = hist.sum()
    return hist / (total + 1e-8)


def is_black_frame(frame_bgr: np.ndarray, threshold: float = 15.0) -> bool:
    """Return True if the frame is predominantly black (fade out / dead screen)."""
    return compute_brightness(frame_bgr) < threshold


def is_static_card(frames: list[np.ndarray], std_threshold: float = 5.0) -> bool:
    """
    Given a list of frames, return True if they are nearly identical
    (static title card / holding screen).
    """
    if len(frames) < 2:
        return False
    grays = [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY).astype(float) for f in frames]
    diffs = [np.mean(np.abs(grays[i] - grays[i - 1])) for i in range(1, len(grays))]
    return float(np.mean(diffs)) < std_threshold


def analyze_visual_segment(
    frames_with_ts: list[dict],
    start_sec: float,
    end_sec: float,
) -> dict:
    """
    Aggregate visual features for frames in [start_sec, end_sec).
    frames_with_ts: list of {timestamp_seconds, frame (BGR np.ndarray)}
    """
    seg_frames = [
        f["frame"]
        for f in frames_with_ts
        if start_sec <= f["timestamp_seconds"] < end_sec
    ]

    if not seg_frames:
        return {
            "mean_brightness": 0.0,
            "mean_color_variance": 0.0,
            "black_frame_ratio": 1.0,
            "is_static": False,
            "n_frames": 0,
        }

    brightnesses = [compute_brightness(f) for f in seg_frames]
    variances = [compute_color_variance(f) for f in seg_frames]
    black_flags = [is_black_frame(f) for f in seg_frames]
    static = is_static_card(seg_frames[:10])  # Check first ~10 frames

    return {
        "mean_brightness": float(np.mean(brightnesses)),
        "mean_color_variance": float(np.mean(variances)),
        "black_frame_ratio": float(np.mean(black_flags)),
        "is_static": static,
        "n_frames": len(seg_frames),
    }


def compute_frame_diff(frame1: np.ndarray, frame2: np.ndarray) -> float:
    """Mean absolute difference between two frames (motion measure)."""
    g1 = cv2.cvtColor(frame1, cv2.COLOR_BGR2GRAY).astype(float)
    g2 = cv2.cvtColor(frame2, cv2.COLOR_BGR2GRAY).astype(float)
    return float(np.mean(np.abs(g1 - g2)))

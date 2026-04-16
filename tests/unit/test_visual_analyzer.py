"""
Unit tests for src/analyzers/visual_analyzer.py
"""

import sys
import os
import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

from src.analyzers.visual_analyzer import (
    compute_brightness,
    compute_color_variance,
    compute_hue_histogram,
    is_black_frame,
    is_static_card,
    analyze_visual_segment,
    compute_frame_diff,
)


def make_solid_frame(color_bgr: tuple, h: int = 100, w: int = 100) -> np.ndarray:
    frame = np.zeros((h, w, 3), dtype=np.uint8)
    frame[:] = color_bgr  # (B, G, R)
    return frame


class TestComputeBrightness:
    def test_black_frame(self):
        frame = make_solid_frame((0, 0, 0))
        assert compute_brightness(frame) == pytest.approx(0.0, abs=1.0)

    def test_white_frame(self):
        frame = make_solid_frame((255, 255, 255))
        assert compute_brightness(frame) == pytest.approx(255.0, abs=1.0)

    def test_mid_gray(self):
        frame = make_solid_frame((128, 128, 128))
        b = compute_brightness(frame)
        assert 120 < b < 140

    def test_returns_float(self):
        frame = make_solid_frame((100, 100, 100))
        assert isinstance(compute_brightness(frame), float)


class TestIsBlackFrame:
    def test_black_is_black(self):
        frame = make_solid_frame((0, 0, 0))
        assert is_black_frame(frame, threshold=15.0) is True

    def test_white_not_black(self):
        frame = make_solid_frame((255, 255, 255))
        assert is_black_frame(frame, threshold=15.0) is False

    def test_near_black(self):
        frame = make_solid_frame((10, 10, 10))
        assert is_black_frame(frame, threshold=15.0) is True


class TestIsStaticCard:
    def test_identical_frames_are_static(self):
        frame = make_solid_frame((200, 100, 50))
        frames = [frame.copy() for _ in range(5)]
        assert is_static_card(frames) is True

    def test_varying_frames_not_static(self):
        frames = [make_solid_frame((i * 20, i * 10, 0)) for i in range(5)]
        assert is_static_card(frames) is False

    def test_single_frame_not_static(self):
        assert is_static_card([make_solid_frame((100, 100, 100))]) is False


class TestComputeHueHistogram:
    def test_returns_correct_bins(self):
        frame = make_solid_frame((128, 0, 0))  # blue frame
        hist = compute_hue_histogram(frame, bins=16)
        assert len(hist) == 16

    def test_normalized(self):
        frame = make_solid_frame((50, 100, 200))
        hist = compute_hue_histogram(frame)
        assert abs(hist.sum() - 1.0) < 0.01


class TestComputeFrameDiff:
    def test_identical_frames_zero_diff(self):
        frame = make_solid_frame((100, 100, 100))
        diff = compute_frame_diff(frame, frame.copy())
        assert diff == pytest.approx(0.0, abs=1.0)

    def test_black_vs_white_large_diff(self):
        black = make_solid_frame((0, 0, 0))
        white = make_solid_frame((255, 255, 255))
        diff = compute_frame_diff(black, white)
        assert diff > 200

    def test_returns_float(self):
        f = make_solid_frame((100, 100, 100))
        assert isinstance(compute_frame_diff(f, f), float)


class TestAnalyzeVisualSegment:
    def test_empty_returns_defaults(self):
        result = analyze_visual_segment([], 0.0, 10.0)
        assert result["n_frames"] == 0
        assert result["black_frame_ratio"] == 1.0

    def test_with_frames(self):
        frame = make_solid_frame((200, 200, 200))
        frames_ts = [{"timestamp_seconds": float(i), "frame": frame.copy()} for i in range(5)]
        result = analyze_visual_segment(frames_ts, 0.0, 5.0)
        assert result["n_frames"] == 5
        assert result["mean_brightness"] > 0
        assert result["black_frame_ratio"] == pytest.approx(0.0, abs=0.1)

    def test_black_frame_ratio(self):
        black = make_solid_frame((0, 0, 0))
        frames_ts = [{"timestamp_seconds": float(i), "frame": black.copy()} for i in range(5)]
        result = analyze_visual_segment(frames_ts, 0.0, 5.0)
        assert result["black_frame_ratio"] > 0.9

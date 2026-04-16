"""
Unit tests for src/analyzers/audio_analyzer.py
"""

import sys
import os
import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

from src.analyzers.audio_analyzer import (
    compute_rms_energy,
    compute_zcr,
    compute_spectral_centroid,
    detect_silence,
    estimate_speech_music_ratio,
    analyze_audio_segment,
)

SR = 16000  # 16kHz test sample rate


def make_sine(freq: float, duration: float, sr: int = SR) -> np.ndarray:
    """Generate a pure sine wave."""
    t = np.linspace(0, duration, int(sr * duration), endpoint=False)
    return (0.5 * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def make_silence(duration: float, sr: int = SR) -> np.ndarray:
    return np.zeros(int(sr * duration), dtype=np.float32)


class TestComputeRMSEnergy:
    def test_sine_nonzero(self):
        y = make_sine(440, 3.0)
        rms = compute_rms_energy(y, SR)
        assert len(rms) > 0
        assert np.all(rms > 0)

    def test_silence_near_zero(self):
        y = make_silence(3.0)
        rms = compute_rms_energy(y, SR)
        assert np.all(rms < 1e-5)

    def test_returns_numpy_array(self):
        y = make_sine(440, 2.0)
        rms = compute_rms_energy(y, SR)
        assert isinstance(rms, np.ndarray)


class TestDetectSilence:
    def test_silence_detected(self):
        rms = np.array([1e-6, 1e-6, 1e-6])
        mask = detect_silence(rms, threshold_db=-45.0)
        assert np.all(mask)

    def test_loud_not_silence(self):
        rms = np.array([0.5, 0.5, 0.5])
        mask = detect_silence(rms, threshold_db=-45.0)
        assert not np.any(mask)

    def test_mixed(self):
        rms = np.array([1e-6, 0.5, 1e-6])
        mask = detect_silence(rms, threshold_db=-45.0)
        assert mask[0] and not mask[1] and mask[2]


class TestEstimateSpeechMusicRatio:
    def test_returns_expected_keys(self):
        y = make_sine(440, 3.0)
        result = estimate_speech_music_ratio(y, SR)
        for key in ["rms", "zcr", "spectral_centroid", "is_silence", "is_music_like", "n_frames"]:
            assert key in result

    def test_n_frames_positive(self):
        y = make_sine(440, 5.0)
        result = estimate_speech_music_ratio(y, SR)
        assert result["n_frames"] > 0

    def test_silence_all_silent(self):
        y = make_silence(3.0)
        result = estimate_speech_music_ratio(y, SR)
        assert np.all(result["is_silence"])

    def test_music_like_for_sine(self):
        # High-frequency sine should look music-like
        y = make_sine(2000, 5.0)
        result = estimate_speech_music_ratio(y, SR)
        assert np.any(result["is_music_like"])


class TestAnalyzeAudioSegment:
    def setup_method(self):
        y = make_sine(440, 10.0)
        self.feats = estimate_speech_music_ratio(y, SR)

    def test_full_segment(self):
        result = analyze_audio_segment(self.feats, 0.0, 10.0)
        assert "mean_rms" in result
        assert "silence_ratio" in result
        assert 0 <= result["silence_ratio"] <= 1

    def test_empty_segment_returns_silent(self):
        result = analyze_audio_segment(self.feats, 100.0, 200.0)
        assert result["is_mostly_silent"] is True

    def test_subsegment(self):
        result = analyze_audio_segment(self.feats, 2.0, 5.0)
        assert result["mean_rms"] >= 0

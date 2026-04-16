"""
audio_analyzer.py – Audio feature extraction for video segmentation.

Extracts per-second features:
- RMS energy (loudness)
- Zero crossing rate
- Spectral centroid (speech vs music heuristic)
- Silence mask
- Music/speech ratio estimation

Depends on librosa and numpy.
"""

from typing import Optional

import librosa
import numpy as np


def load_audio(wav_path: str, sr: int = 16000) -> tuple[np.ndarray, int]:
    """Load a WAV file and return (waveform, sample_rate)."""
    y, sr_loaded = librosa.load(wav_path, sr=sr, mono=True)
    return y, sr_loaded


def compute_rms_energy(y: np.ndarray, sr: int, frame_duration: float = 1.0) -> np.ndarray:
    """
    Compute RMS energy in non-overlapping windows of `frame_duration` seconds.
    Returns array of shape (n_frames,).
    """
    hop_length = int(sr * frame_duration)
    frame_length = hop_length
    rms = librosa.feature.rms(y=y, frame_length=frame_length, hop_length=hop_length)[0]
    return rms


def compute_zcr(y: np.ndarray, sr: int, frame_duration: float = 1.0) -> np.ndarray:
    """Zero crossing rate per window."""
    hop_length = int(sr * frame_duration)
    frame_length = hop_length
    zcr = librosa.feature.zero_crossing_rate(y, frame_length=frame_length, hop_length=hop_length)[0]
    return zcr


def compute_spectral_centroid(y: np.ndarray, sr: int, frame_duration: float = 1.0) -> np.ndarray:
    """Spectral centroid per window (Hz). Higher → brighter / more music-like."""
    hop_length = int(sr * frame_duration)
    n_fft = min(hop_length, 2048)
    centroid = librosa.feature.spectral_centroid(y=y, sr=sr, n_fft=n_fft, hop_length=hop_length)[0]
    return centroid


def detect_silence(rms: np.ndarray, threshold_db: float = -45.0) -> np.ndarray:
    """
    Return boolean mask where True = silence.
    threshold_db: silence threshold in dBFS.
    """
    # Convert RMS to dBFS (reference 1.0 full-scale)
    rms_db = 20 * np.log10(np.maximum(rms, 1e-10))
    return rms_db < threshold_db


def estimate_speech_music_ratio(
    y: np.ndarray, sr: int, frame_duration: float = 1.0
) -> dict:
    """
    Heuristic estimation of speech vs music ratio per second window.
    Music tends to have:
      - High spectral centroid
      - Regular zero-crossing patterns
      - Non-zero energy (not silence)

    Returns dict with arrays: {rms, zcr, spectral_centroid, is_silence, is_music_like}
    """
    rms = compute_rms_energy(y, sr, frame_duration)
    zcr = compute_zcr(y, sr, frame_duration)
    sc = compute_spectral_centroid(y, sr, frame_duration)
    silence_mask = detect_silence(rms)

    # Normalize features for scoring
    sc_norm = sc / (sr / 2)  # 0..1 range
    # Heuristic: music-like if centroid > 0.15 of Nyquist and ZCR is moderate-high
    is_music_like = (~silence_mask) & (sc_norm > 0.15) & (zcr > 0.05)

    n = min(len(rms), len(zcr), len(sc))
    return {
        "rms": rms[:n],
        "zcr": zcr[:n],
        "spectral_centroid": sc[:n],
        "is_silence": silence_mask[:n],
        "is_music_like": is_music_like[:n],
        "n_frames": n,
        "frame_duration_seconds": frame_duration,
    }


def analyze_audio_segment(
    audio_features: dict,
    start_sec: float,
    end_sec: float,
) -> dict:
    """
    Aggregate audio features for a time segment [start_sec, end_sec].
    Returns summary statistics for the segment.
    """
    dur = audio_features["frame_duration_seconds"]
    start_idx = int(start_sec / dur)
    end_idx = int(end_sec / dur)
    n = audio_features["n_frames"]
    start_idx = max(0, min(start_idx, n))
    end_idx = max(start_idx, min(end_idx, n))

    if start_idx >= end_idx:
        return {
            "mean_rms": 0.0,
            "silence_ratio": 1.0,
            "music_ratio": 0.0,
            "mean_spectral_centroid": 0.0,
            "is_mostly_silent": True,
            "is_mostly_music": False,
        }

    rms_seg = audio_features["rms"][start_idx:end_idx]
    silence_seg = audio_features["is_silence"][start_idx:end_idx]
    music_seg = audio_features["is_music_like"][start_idx:end_idx]
    sc_seg = audio_features["spectral_centroid"][start_idx:end_idx]

    silence_ratio = float(np.mean(silence_seg))
    music_ratio = float(np.mean(music_seg))

    return {
        "mean_rms": float(np.mean(rms_seg)),
        "silence_ratio": silence_ratio,
        "music_ratio": music_ratio,
        "mean_spectral_centroid": float(np.mean(sc_seg)),
        "is_mostly_silent": silence_ratio > 0.7,
        "is_mostly_music": music_ratio > 0.5,
    }

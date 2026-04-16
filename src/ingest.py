"""
ingest.py – Video ingestion and metadata extraction.
Uses ffprobe/ffmpeg (via subprocess) to get video metadata,
extract audio to WAV, and sample frames as numpy arrays.
"""

import json
import os
import subprocess
import tempfile
from pathlib import Path
from typing import Optional

import cv2
import numpy as np


# ---------------------------------------------------------------------------
# Metadata
# ---------------------------------------------------------------------------

def get_video_metadata(video_path: str) -> dict:
    """Return a dict with duration_seconds, resolution, fps, codec, etc."""
    cmd = [
        "ffprobe", "-v", "quiet",
        "-print_format", "json",
        "-show_streams", "-show_format",
        str(video_path),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"ffprobe failed on '{video_path}': {result.stderr}")

    info = json.loads(result.stdout)
    video_stream = next(
        (s for s in info.get("streams", []) if s.get("codec_type") == "video"),
        None,
    )
    audio_stream = next(
        (s for s in info.get("streams", []) if s.get("codec_type") == "audio"),
        None,
    )

    duration = float(info["format"].get("duration", 0))
    width = int(video_stream.get("width", 0)) if video_stream else 0
    height = int(video_stream.get("height", 0)) if video_stream else 0

    # Parse fps
    fps_raw = video_stream.get("r_frame_rate", "0/1") if video_stream else "0/1"
    try:
        num, den = fps_raw.split("/")
        fps = float(num) / float(den) if float(den) else 0.0
    except Exception:
        fps = 0.0

    return {
        "duration_seconds": duration,
        "resolution": f"{width}x{height}",
        "width": width,
        "height": height,
        "fps": fps,
        "has_audio": audio_stream is not None,
        "video_codec": video_stream.get("codec_name", "unknown") if video_stream else "unknown",
        "audio_codec": audio_stream.get("codec_name", "unknown") if audio_stream else "none",
    }


# ---------------------------------------------------------------------------
# Audio extraction
# ---------------------------------------------------------------------------

def extract_audio(video_path: str, out_wav_path: str, sample_rate: int = 16000) -> str:
    """Extract audio from a video file to a mono WAV file."""
    cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-i", str(video_path),
        "-vn",
        "-ar", str(sample_rate),
        "-ac", "1",
        "-f", "wav",
        str(out_wav_path),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"ffmpeg audio extraction failed: {result.stderr}")
    return out_wav_path


# ---------------------------------------------------------------------------
# Frame extraction
# ---------------------------------------------------------------------------

def extract_frames(
    video_path: str,
    sample_fps: float = 1.0,
    resize: Optional[tuple] = (320, 180),
) -> list[dict]:
    """
    Extract frames from video at `sample_fps` frames per second.
    Returns a list of dicts: {timestamp_seconds: float, frame: np.ndarray (BGR)}
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    native_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    frame_interval = max(1, int(round(native_fps / sample_fps)))

    frames = []
    frame_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if frame_idx % frame_interval == 0:
            ts = frame_idx / native_fps
            if resize:
                frame = cv2.resize(frame, resize)
            frames.append({"timestamp_seconds": ts, "frame": frame})
        frame_idx += 1

    cap.release()
    return frames


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------

def seconds_to_formatted(seconds: float) -> str:
    """Convert float seconds to HH:MM:SS.mmm string."""
    total_ms = int(round(seconds * 1000))
    ms = total_ms % 1000
    s = (total_ms // 1000) % 60
    m = (total_ms // 60000) % 60
    h = total_ms // 3600000
    return f"{h:02d}:{m:02d}:{s:02d}.{ms:03d}"

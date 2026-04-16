"""
feature_aggregator.py – Combines multimodal signals into per-segment feature vectors.

For each scene/candidate segment, aggregates:
- Audio features (energy, silence, music)
- Visual features (brightness, color variance, motion)
- Speech features (speech ratio, keyword hints)
- Temporal context (position in video)
"""

from typing import Optional


def aggregate_segment_features(
    scene: dict,
    video_duration: float,
    audio_features: Optional[dict],
    frames_with_ts: list[dict],
    motion_scores: list[dict],
    transcript_segments: list[dict],
) -> dict:
    """
    Aggregate all modality features for a single scene/candidate segment.

    Args:
        scene: {start_seconds, end_seconds, duration_seconds}
        video_duration: total video duration in seconds
        audio_features: output of audio_analyzer.estimate_speech_music_ratio()
        frames_with_ts: list of {timestamp_seconds, frame}
        motion_scores: output of motion_analyzer.compute_motion_scores()
        transcript_segments: Whisper segment list

    Returns:
        dict with all aggregated features + original scene boundaries.
    """
    start = scene["start_seconds"]
    end = scene["end_seconds"]
    duration = scene["duration_seconds"]

    # Positional context (normalized 0..1)
    position_ratio = start / max(video_duration, 1)  # Where in video

    # Audio features
    audio = _empty_audio()
    if audio_features:
        from src.analyzers.audio_analyzer import analyze_audio_segment
        audio = analyze_audio_segment(audio_features, start, end)

    # Visual features
    from src.analyzers.visual_analyzer import analyze_visual_segment
    visual = analyze_visual_segment(frames_with_ts, start, end)

    # Motion features
    from src.analyzers.motion_analyzer import analyze_motion_segment
    motion = analyze_motion_segment(motion_scores, start, end)

    # Speech features
    from src.analyzers.speech_analyzer import analyze_transcript_segment
    speech = analyze_transcript_segment(transcript_segments, start, end)

    return {
        "start_seconds": start,
        "end_seconds": end,
        "duration_seconds": duration,
        "position_ratio": position_ratio,
        # Audio
        "silence_ratio": audio["silence_ratio"],
        "music_ratio": audio["music_ratio"],
        "mean_rms": audio["mean_rms"],
        "is_mostly_silent": audio["is_mostly_silent"],
        "is_mostly_music": audio["is_mostly_music"],
        # Visual
        "mean_brightness": visual["mean_brightness"],
        "mean_color_variance": visual["mean_color_variance"],
        "black_frame_ratio": visual["black_frame_ratio"],
        "is_static_visual": visual["is_static"],
        # Motion
        "mean_motion": motion["mean_motion"],
        "is_low_motion": motion["is_low_motion"],
        "has_scene_cut": motion["has_scene_cut"],
        # Speech
        "speech_ratio": speech["speech_ratio"],
        "has_no_speech": speech["has_no_speech"],
        "is_repeat_phrase": speech["is_repeat_phrase"],
        "speech_type_hints": speech["detected_type_hints"],
        "transcript_text": speech.get("text", ""),
    }


def _empty_audio() -> dict:
    return {
        "silence_ratio": 0.0,
        "music_ratio": 0.0,
        "mean_rms": 0.0,
        "is_mostly_silent": False,
        "is_mostly_music": False,
    }

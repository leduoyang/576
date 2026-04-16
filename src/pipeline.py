"""
pipeline.py – Orchestrates all stages of the video segmentation pipeline.

Stages:
1. Ingest: Extract metadata, audio, frames
2. Scene Detection: Identify shot boundaries (candidate segment boundaries)
3. Multimodal Analysis: Per-scene feature extraction (audio, visual, motion, speech)
4. Segmentation: Classify and merge segments
5. Output: Build JSON result
"""

import os
import sys
import tempfile
from pathlib import Path
from typing import Optional

from tqdm import tqdm


def run_pipeline(
    video_path: str,
    whisper_model: str = "base",
    sample_fps: float = 1.0,
    scene_threshold: float = 27.0,
    language: Optional[str] = None,
    skip_transcription: bool = False,
    verbose: bool = True,
) -> dict:
    """
    Run the full segmentation pipeline on a video file.

    Args:
        video_path:        Path to input video
        whisper_model:     Whisper model size (tiny/base/small/medium/large)
        sample_fps:        Frames per second for visual sampling (default 1)
        scene_threshold:   PySceneDetect threshold (lower = more cuts)
        language:          ISO language code for Whisper (None = auto-detect)
        skip_transcription: Skip Whisper if True (faster, no speech features)
        verbose:           Print progress messages

    Returns:
        dict: Full JSON result
    """
    video_path = str(video_path)
    _log(verbose, f"=== Video Segmentation Pipeline ===")
    _log(verbose, f"Input: {video_path}")

    # ------------------------------------------------------------------
    # Stage 1: Ingest
    # ------------------------------------------------------------------
    _log(verbose, "\n[1/5] Extracting video metadata...")
    from src.ingest import get_video_metadata, extract_audio, extract_frames
    metadata = get_video_metadata(video_path)
    duration = metadata["duration_seconds"]
    _log(verbose, f"  Duration: {duration:.1f}s | Resolution: {metadata['resolution']} | FPS: {metadata['fps']:.2f}")

    # Extract audio to temp WAV
    audio_features = None
    transcript_segments = []
    with tempfile.TemporaryDirectory() as tmpdir:
        wav_path = os.path.join(tmpdir, "audio.wav")

        if metadata["has_audio"]:
            _log(verbose, "\n[2/5] Extracting audio...")
            extract_audio(video_path, wav_path)

            _log(verbose, "  Analyzing audio features...")
            from src.analyzers.audio_analyzer import load_audio, estimate_speech_music_ratio
            y, sr = load_audio(wav_path)
            audio_features = estimate_speech_music_ratio(y, sr, frame_duration=1.0)

            if not skip_transcription:
                _log(verbose, f"  Transcribing speech (Whisper '{whisper_model}')...")
                from src.analyzers.speech_analyzer import transcribe_audio
                transcript_segments = transcribe_audio(wav_path, model_name=whisper_model, language=language)
                _log(verbose, f"  Got {len(transcript_segments)} transcript segments")
            else:
                _log(verbose, "  Skipping transcription (--skip-transcription)")
        else:
            _log(verbose, "\n[2/5] No audio track found – skipping audio analysis")

        # ------------------------------------------------------------
        # Stage 3: Visual analysis (frames)
        # ------------------------------------------------------------
        _log(verbose, f"\n[3/5] Sampling frames at {sample_fps} fps...")
        frames_with_ts = extract_frames(video_path, sample_fps=sample_fps, resize=(320, 180))
        _log(verbose, f"  Extracted {len(frames_with_ts)} frames")

        from src.analyzers.motion_analyzer import compute_motion_scores
        motion_scores = compute_motion_scores(frames_with_ts)

        # ------------------------------------------------------------
        # Stage 4a: Scene Detection
        # ------------------------------------------------------------
        _log(verbose, "\n[4/5] Detecting scene boundaries...")
        from src.analyzers.scene_detector import (
            detect_scenes_scenedetect, merge_short_scenes, split_long_scenes
        )
        scenes = detect_scenes_scenedetect(video_path, threshold=scene_threshold)
        _log(verbose, f"  Found {len(scenes)} raw scenes")

        # Ensure last scene covers end of video
        if scenes and scenes[-1]["end_seconds"] < duration - 0.5:
            scenes[-1]["end_seconds"] = duration
            scenes[-1]["duration_seconds"] = duration - scenes[-1]["start_seconds"]
        if not scenes:
            scenes = [{"start_seconds": 0.0, "end_seconds": duration, "duration_seconds": duration}]

        scenes = merge_short_scenes(scenes, min_duration=2.0)
        scenes = split_long_scenes(scenes, max_duration=120.0)
        _log(verbose, f"  After merge/split: {len(scenes)} candidate segments")

        # ------------------------------------------------------------
        # Stage 4b: Feature extraction + classification
        # ------------------------------------------------------------
        _log(verbose, "\n[5/5] Classifying segments...")
        from segmenter.feature_aggregator import aggregate_segment_features

        feature_list = []
        for scene in tqdm(scenes, desc="  Aggregating features", disable=not verbose):
            feats = aggregate_segment_features(
                scene=scene,
                video_duration=duration,
                audio_features=audio_features,
                frames_with_ts=frames_with_ts,
                motion_scores=motion_scores,
                transcript_segments=transcript_segments,
            )
            feature_list.append(feats)

        import importlib
        try:
            algo_module = importlib.import_module(f"algorithms.{algorithm_name}")
            classifier_func = algo_module.classify_all_segments
        except (ImportError, AttributeError) as e:
            raise ValueError(f"Algorithm '{algorithm_name}' not found or improperly formatted. Make sure algorithms/{algorithm_name}.py exists.") from e

        classified = classifier_func(feature_list, duration)
        _log(verbose, f"  Classified {len(classified)} segments using algorithm '{algorithm_name}'")

        # Summary
        if verbose:
            from segmenter.classifier import CONTENT
            content_count = sum(1 for s in classified if s["is_content"])
            nc_count = len(classified) - content_count
            _log(verbose, f"  Content: {content_count} | Non-content: {nc_count}")
            types = {}
            for s in classified:
                t = s["segment_type"]
                types[t] = types.get(t, 0) + 1
            for t, cnt in sorted(types.items()):
                _log(verbose, f"    {t}: {cnt}")

    # ------------------------------------------------------------------
    # Stage 5: Output
    # ------------------------------------------------------------------
    from src.output_generator import build_output
    result = build_output(video_path, metadata, classified)
    return result


def _log(verbose: bool, msg: str):
    if verbose:
        print(msg)

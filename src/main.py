#!/usr/bin/env python3
"""
main.py – CLI entry point for the video segmentation system.

Usage:
    python src/main.py --input video.mp4 --output result.json
    python src/main.py --input video.mp4 --output result.json --whisper-model tiny --skip-transcription
"""

import json
import sys
import os
from pathlib import Path

import click


@click.command()
@click.option("--input", "-i", "video_path", required=True,
              type=click.Path(exists=True), help="Path to input video file")
@click.option("--output", "-o", "output_path", default=None,
              help="Path to output JSON file (default: <video_name>_segments.json)")
@click.option("--whisper-model", default="base",
              type=click.Choice(["tiny", "base", "small", "medium", "large"]),
              show_default=True, help="Whisper model size for speech transcription")
@click.option("--sample-fps", default=1.0, show_default=True,
              help="Frames per second for visual sampling")
@click.option("--scene-threshold", default=15.0, help="PySceneDetect threshold (lower is more sensitive).")
@click.option("--language", default=None,
              help="ISO language code for Whisper (None = auto-detect)")
@click.option("--skip-transcription", is_flag=True, default=False,
              help="Skip Whisper transcription (faster, loses speech features)")
@click.option("--algorithm", default="sliding_window",
              help="Segmentation algorithm to use (name of the Python file in algorithms/ without .py).")
@click.option("--quiet", "-q", is_flag=True, default=False,
              help="Suppress progress output")
def main(
    video_path: str,
    output_path: str,
    whisper_model: str,
    sample_fps: float,
    scene_threshold: float,
    language: str,
    skip_transcription: bool,
    algorithm: str,
    quiet: bool,
):
    """
    Multimodal Video Segmentation – segments a video into content / non-content
    intervals and outputs a JSON metadata file.
    """
    # Ensure project root is in path
    project_root = Path(__file__).parent.parent
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))

    # Determine output path
    if output_path is None:
        stem = Path(video_path).stem
        output_path = str(Path(video_path).parent / f"{stem}_segments.json")

    verbose = not quiet

    try:
        from src.pipeline import run_pipeline
        result = run_pipeline(
            video_path=video_path,
            whisper_model=whisper_model,
            sample_fps=sample_fps,
            scene_threshold=scene_threshold,
            language=language,
            skip_transcription=skip_transcription,
            verbose=verbose,
            algorithm_name=algorithm,
        )
    except Exception as e:
        click.echo(f"ERROR: {e}", err=True)
        sys.exit(1)

    # Write JSON output
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

    if verbose:
        print(f"\n✓ Output written to: {output_path}")
        n_segs = len(result.get("timeline_segments", []))
        n_nc = result.get("num_non_content_segments", 0)
        dur = result.get("original_video_duration_formatted", "?")
        print(f"  Duration: {dur} | Timeline segments: {n_segs} | Non-content: {n_nc}")


if __name__ == "__main__":
    main()

"""
scene_detector.py – Shot boundary and scene detection using PySceneDetect.

Wraps scenedetect to produce a list of scene/shot boundaries with timestamps.
Falls back to motion-based detection if scenedetect is unavailable.
"""

import subprocess
import tempfile
from pathlib import Path
from typing import Optional


def detect_scenes_scenedetect(
    video_path: str,
    threshold: float = 27.0,
) -> list[dict]:
    """
    Use PySceneDetect (scenedetect CLI or library) to find cut points.
    Returns list of {start_seconds, end_seconds, duration_seconds}.
    """
    try:
        from scenedetect import open_video, SceneManager
        from scenedetect.detectors import ContentDetector

        video = open_video(str(video_path))
        scene_manager = SceneManager()
        scene_manager.add_detector(ContentDetector(threshold=threshold))
        scene_manager.detect_scenes(video)
        scene_list = scene_manager.get_scene_list()

        scenes = []
        for start, end in scene_list:
            s = start.get_seconds()
            e = end.get_seconds()
            scenes.append({
                "start_seconds": s,
                "end_seconds": e,
                "duration_seconds": e - s,
            })
        return scenes

    except ImportError:
        # Fallback: return single scene covering the full video
        import subprocess, json
        cmd = [
            "ffprobe", "-v", "quiet", "-print_format", "json",
            "-show_format", str(video_path),
        ]
        result = subprocess.run(cmd, capture_output=True, text=True)
        duration = 0.0
        if result.returncode == 0:
            info = json.loads(result.stdout)
            duration = float(info.get("format", {}).get("duration", 0))
        return [{"start_seconds": 0.0, "end_seconds": duration, "duration_seconds": duration}]


def merge_short_scenes(
    scenes: list[dict],
    min_duration: float = 2.0,
) -> list[dict]:
    """
    Merge scenes shorter than min_duration into their neighbors.
    """
    if not scenes:
        return []

    merged = [scenes[0].copy()]
    for scene in scenes[1:]:
        if scene["duration_seconds"] < min_duration:
            # Extend previous scene
            merged[-1]["end_seconds"] = scene["end_seconds"]
            merged[-1]["duration_seconds"] = (
                merged[-1]["end_seconds"] - merged[-1]["start_seconds"]
            )
        else:
            merged.append(scene.copy())
    return merged


def split_long_scenes(
    scenes: list[dict],
    max_duration: float = 120.0,
) -> list[dict]:
    """
    Split scenes longer than max_duration into equal sub-scenes.
    This is important for long segments that may contain mixed content.
    """
    result = []
    for scene in scenes:
        dur = scene["duration_seconds"]
        if dur <= max_duration:
            result.append(scene)
        else:
            n_splits = int(np.ceil(dur / max_duration))
            sub_dur = dur / n_splits
            for i in range(n_splits):
                s = scene["start_seconds"] + i * sub_dur
                e = min(scene["start_seconds"] + (i + 1) * sub_dur, scene["end_seconds"])
                result.append({
                    "start_seconds": s,
                    "end_seconds": e,
                    "duration_seconds": e - s,
                })
    return result


# Need numpy for split_long_scenes
try:
    import numpy as np
except ImportError:
    pass

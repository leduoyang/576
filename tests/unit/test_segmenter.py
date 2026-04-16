"""
Unit tests for segmenter/classifier.py (Sequence-Level Classifier)
"""

import sys
import os
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

from algorithms.sliding_window import (
    classify_all_segments,
    CONTENT, AD,
)

def make_features(**overrides) -> dict:
    """Default 'content' scene features, override any field for testing."""
    defaults = {
        "start_seconds": 0.0,
        "end_seconds": 5.0,
        "duration_seconds": 5.0,
        "position_ratio": 0.5,
        "silence_ratio": 0.0,
        "music_ratio": 0.0,
        "mean_rms": 0.1,
        "is_mostly_silent": False,
        "is_mostly_music": False,
        "mean_brightness": 150.0,
        "mean_color_variance": 30.0,
        "black_frame_ratio": 0.0,
        "is_static_visual": False,
        "mean_motion": 15.0,
        "is_low_motion": False,
        "has_scene_cut": True,
        "speech_ratio": 0.5,
        "has_no_speech": False,
        "is_repeat_phrase": False,
        "speech_type_hints": [],
        "transcript_text": "hello this is the video",
    }
    defaults.update(overrides)
    return defaults


class TestSequenceClassifier:
    def test_single_scene_is_content(self):
        f1 = make_features(start_seconds=0.0, end_seconds=10.0, duration_seconds=10.0)
        res = classify_all_segments([f1], 10.0)
        assert len(res) == 1
        assert res[0]["segment_type"] == CONTENT

    def test_standard_30s_ad_block(self):
        # 6 scenes of 5 seconds each, high cut density, contains ad keyword
        scenes = []
        for i in range(6):
            scenes.append(make_features(
                start_seconds=i*5.0,
                end_seconds=(i+1)*5.0,
                duration_seconds=5.0,
                speech_type_hints=["ad"] if i == 0 else []
            ))
        res = classify_all_segments(scenes, 30.0)
        
        # Should be classified as 1 merged AD segment
        assert len(res) == 1
        assert res[0]["segment_type"] == AD
        assert res[0]["duration_seconds"] == pytest.approx(30.0)
        assert res[0]["is_content"] is False

    def test_blocks_mixed_with_content(self):
        # 30s content, 15s ad, 30s content
        scenes = [
            make_features(start_seconds=0.0, end_seconds=30.0, duration_seconds=30.0),
            
            # Ad Block (3 scenes of 5s)
            make_features(start_seconds=30.0, end_seconds=35.0, duration_seconds=5.0,
                          black_frame_ratio=0.1, speech_type_hints=["commercial"]),
            make_features(start_seconds=35.0, end_seconds=40.0, duration_seconds=5.0),
            make_features(start_seconds=40.0, end_seconds=45.0, duration_seconds=5.0,
                          black_frame_ratio=0.1),
                          
            make_features(start_seconds=45.0, end_seconds=75.0, duration_seconds=30.0)
        ]
        
        res = classify_all_segments(scenes, 75.0)
        assert len(res) == 3
        
        assert res[0]["segment_type"] == CONTENT
        assert res[0]["duration_seconds"] == pytest.approx(30.0)
        
        assert res[1]["segment_type"] == AD
        assert res[1]["duration_seconds"] == pytest.approx(15.0)
        
        assert res[2]["segment_type"] == CONTENT
        assert res[2]["duration_seconds"] == pytest.approx(30.0)
        
    def test_ignores_non_ad_durations(self):
        # An 8-second block with lots of cuts but doesn't map to standard ad length
        scenes = []
        for i in range(4):
            scenes.append(make_features(
                start_seconds=i*2.0, end_seconds=(i+1)*2.0, duration_seconds=2.0,
                music_ratio=1.0, speech_type_hints=["ad"]
            ))
        res = classify_all_segments(scenes, 8.0)
        
        # 8 seconds is far from standard ad target (15.0) which has tolerance 4.0
        assert len(res) == 1
        assert res[0]["segment_type"] == CONTENT

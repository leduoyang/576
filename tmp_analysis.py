import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from src.pipeline import run_pipeline

if __name__ == "__main__":
    test_vid = "/Users/yangleduo/Downloads/dataset/videos_with_ads/test_001.mp4"
    result = run_pipeline(
        video_path=test_vid,
        whisper_model="tiny",
        skip_transcription=True,  # skip whisper for speed to just look at visual/audio cuts
        verbose=False
    )
    
    # We want to see the RAW features before classification, but pipeline returns only final output!
    # Wait, pipeline.py doesn't return raw features. Let's just patch pipeline.py or read from where it's called.
    pass

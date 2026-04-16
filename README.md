# Video Segmentation Platform

This project provides a robust, multimodal pipeline for processing long-form video, extracting audio/visual features, generating transcription, detecting scene boundaries, and classifying segments (specifically isolating "Inserted Ads").

It serves as the base infrastructure for our team to develop, test, and iterate on different segmentation algorithms.

## 1. Setup

### Prerequisites
- Native dependencies: `ffmpeg` must be installed and accessible in your system PATH.
- Python 3.9+

### Installation
```bash
# Clone the repository
# cd video-segmentation

# Install Python requirements
pip install -r requirements.txt
```

## 2. Where and What Are the Existing Common Functions?

The core architecture separates **processing/feature-extraction** from the **segmentation business logic**.

Core pipeline (`src/pipeline.py`) performs the following 5 steps:
1. **Video Ingest** (`src/ingest.py`): Parses resolution, duration, and extracts uniform frames.
2. **Audio Analysis** (`src/analyzers/audio_analyzer.py`): Computes volume (RMS), zero-crossing rate, silence ratio, and evaluates music vs. speech boundaries.
3. **Visual Analysis** (`src/analyzers/visual_analyzer.py`): Computes brightness, frame differences, hue histograms, black frames, and identifies static title cards.
4. **Motion Analysis** (`src/analyzers/motion_analyzer.py`): Rates action speed and flags low-motion/talking-head sequences.
5. **Transcription** (`src/analyzers/speech_analyzer.py`): Uses OpenAI Whisper to detect speech and provide transcript text (can be skipped with `--skip-transcription` for faster testing).

**Feature Aggregator** (`segmenter/feature_aggregator.py`): PySceneDetect is used to cut the video into individual visual “shots” (scenes). For every scene, all corresponding audio, motion, visual, and transcript features are aggregated into a single dictionary: a `feature`.

Your goal is strictly to evaluate these feature dictionaries!

## 3. Where to Add Your Own Logic and Algorithm

All segmentation business logic lives in the `algorithms/` folder.

1. Open `algorithms/your_algorithm.py`.
2. This file contains a template `classify_all_segments(features_list, ...)` function.
3. You will receive the full `features_list` for the entire video. You can iterate through it and assign `segment_type = "ad"` or `segment_type = "video_content"` for each block based on heuristics or ML.
4. You don't need to worry about JSON formatting, timestamp mapping, or saving outputs; the pipeline strictly uses your classifications to do that automatically!

*Note: For reference, `algorithms/sliding_window.py` contains our baseline rule-based sliding window ad detector.*

## 4. How to Test

You can run the full pipeline and tell it to use your specific algorithm using the `--algorithm` CLI flag. The name of the file (without `.py`) is your algorithm name.

```bash
# Run with your algorithm (defaults to fast mode without Whisper transcription)
python src/main.py --input /path/to/test_video.mp4 --output result.json --algorithm your_algorithm --skip-transcription

# Run with our baseline sliding window algorithm
python src/main.py --input /path/to/test_video.mp4 --output baseline_result.json --algorithm sliding_window

# Run with Whisper enabled for full keyword parsing (takes ~5-10 mins)
python src/main.py --input /path/to/test_video.mp4 --output full_result.json --algorithm your_algorithm --whisper-model tiny
```

To run unit tests (ensure you haven't broken the pipeline):
```bash
pytest tests/unit/ -v
```

### Tips for Analyzing Test Datasets
- Inserted Ads typically span exactly 15s, 30s, 60s, or 120s blocks.
- They usually start/end with a scene cut.
- Use `--scene-threshold` carefully: A lower number (e.g., `15.0`) detects softer transitions and fades, but creates many more micro-scenes. The default is `15.0`.

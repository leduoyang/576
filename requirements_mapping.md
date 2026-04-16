# Requirements → Code Mapping

## Project Requirement 1: Ingest Long-Form Video

> Accept educational lectures, podcasts, gaming streams, interviews, talk shows, movies, news clips

| Requirement | Implementation |
|---|---|
| Accept video input | `src/main.py` – CLI `--input` flag, any ffmpeg-compatible format |
| Extract duration/resolution | `src/ingest.get_video_metadata()` – uses ffprobe |
| Extract audio | `src/ingest.extract_audio()` – 16kHz mono WAV via ffmpeg |
| Sample frames | `src/ingest.extract_frames()` – configurable fps via OpenCV |

---

## Project Requirement 2: Use Multiple Modalities

> Audio frequency analysis, visual frame color structure, motion between frames, speech transcripts

| Modality | Implementation |
|---|---|
| **Audio frequency / energy** | `src/analyzers/audio_analyzer.compute_rms_energy()`, `compute_spectral_centroid()` |
| **Silence detection** | `src/analyzers/audio_analyzer.detect_silence()` |
| **Music vs speech heuristic** | `src/analyzers/audio_analyzer.estimate_speech_music_ratio()` |
| **Visual color structure** | `src/analyzers/visual_analyzer.compute_color_variance()`, `compute_hue_histogram()` |
| **Brightness / fade detection** | `src/analyzers/visual_analyzer.compute_brightness()`, `is_black_frame()` |
| **Static card detection** | `src/analyzers/visual_analyzer.is_static_card()` |
| **Motion between frames** | `src/analyzers/motion_analyzer.compute_motion_scores()` – frame differencing |
| **Shot boundary detection** | `src/analyzers/scene_detector.detect_scenes_scenedetect()` – PySceneDetect |
| **Speech transcription** | `src/analyzers/speech_analyzer.transcribe_audio()` – OpenAI Whisper |
| **Keyword signal extraction** | `src/analyzers/speech_analyzer.analyze_transcript_segment()` – 4 categories |
| **Boilerplate detection** | `src/analyzers/speech_analyzer.detect_repeated_boilerplate()` – n-gram repetition |

---

## Project Requirement 3: Segment Classification (Content vs Non-Content)

> Taxonomy: intro, outro, sponsorship/ad, self-promotion, recap, transition, dead air, holding screen, content

| Segment Type | Classification Rule (in `segmenter/classifier.py`) |
|---|---|
| `dead_air` | `silence_ratio > 0.85` AND `brightness < 20` OR silence + no speech |
| `transition` | Duration < 3s AND `black_frame_ratio > 0.7` OR static |
| `holding_screen` | Static visual AND `silence_ratio > 0.6` AND normal brightness |
| `intro` | Keyword "intro" OR `position < 6%` AND music/no-speech |
| `outro` | Keyword "outro" OR `position > 93%` AND music/no-speech |
| `ad` | Keyword "ad" OR music-dominant AND no speech AND mid-video |
| `recap` | Keyword "recap" OR repeated phrase flag |
| `self_promotion` | Keyword "self_promotion" |
| `content` | All other cases (default) |

**Feature aggregation**: `segmenter/feature_aggregator.aggregate_segment_features()` – combines all modality features per scene into a single feature vector.

**Segment merging**: `segmenter/classifier._merge_adjacent()` – merges consecutive same-type segments.

---

## Project Requirement 4: JSON Output with Timeline Segments

> Timeline with labeled segments, content map navigable by end users

| Output Field | Implementation |
|---|---|
| `video_filename` | `src/output_generator.build_output()` |
| `original_video_duration_seconds` | from `src/ingest.get_video_metadata()` |
| `original_video_duration_formatted` | `src/ingest.seconds_to_formatted()` |
| `timeline_segments[]` | `src/output_generator._build_timeline()` |
| `non_content_segments[]` | `src/output_generator._build_inserted_ads()` |
| Timestamp formatting (HH:MM:SS.mmm) | `src/ingest.seconds_to_formatted()` |
| Segment type labels | `segmenter/classifier.classify_segment()` |

---

## Project Requirement 5: Interactive Player with Navigation

> Play, stop, skip to next segment; interactive timeline; "Play Content Only" / "Skip Non-Content"

| Feature | Implementation |
|---|---|
| Video playback | `player/player.js` – HTML5 `<video>` element |
| Interactive timeline bar | `player/player.js renderTimeline()` – color-coded click-to-seek |
| Progress bar with segment overlays | `player/player.js renderProgressOverlays()` |
| Segment list panel | `player/player.js renderSegmentList()` – per-card play/skip |
| **Play Content Only** mode | `player/player.js` – auto-skips non-content on `timeupdate` |
| **Skip Non-Content** mode | `player/player.js` – skips ahead when non-content starts |
| Previous/Next segment nav | `btnPrev`, `btnNext` click handlers |
| Current segment badge | `player/player.js updateBadge()` – live overlay |
| Keyboard shortcuts | `document.keydown` – Space, ←→, N, P |
| Statistics panel | Displays duration, non-content count, segment count |

---

## Test Coverage

| Test File | Module Tested | What's Covered |
|---|---|---|
| `tests/unit/test_ingest.py` | `src/ingest.py` | Metadata extraction, frame sampling, audio extraction, `seconds_to_formatted` |
| `tests/unit/test_audio_analyzer.py` | `src/analyzers/audio_analyzer.py` | RMS energy, silence detection, speech/music ratio, segment aggregation |
| `tests/unit/test_visual_analyzer.py` | `src/analyzers/visual_analyzer.py` | Brightness, black frame, static card, histograms, frame diff |
| `tests/unit/test_segmenter.py` | `segmenter/classifier.py` | All 9 classification rules, merge-adjacent logic |
| `tests/unit/test_output_generator.py` | `src/output_generator.py` | Schema validation, timestamp formatting, JSON serializability |
| `tests/e2e/test_pipeline_e2e.py` | Full pipeline + CLI | Timeline coverage, schema, monotonic timestamps, CLI subprocess |

---

## Todo / Future Improvements

- [ ] **ML classifier**: Replace rule-based with a trained model (e.g., fine-tuned on labeled video datasets)
- [ ] **Logo/watermark detection**: Detect sponsor overlays that appear for fixed durations
- [ ] **Repetition across episodes**: Cross-episode boilerplate detection (requires multiple videos)
- [ ] **Speaker diarization**: Identify different speakers (host vs guest vs ad voiceover)
- [ ] **Confidence scores**: Output a confidence score per segment type classification
- [ ] **WebVTT/SRT export**: Export timeline as subtitle/chapter file for media players
- [ ] **Batch processing**: Process multiple videos in a directory
- [ ] **GPU acceleration**: Optional Whisper GPU mode; OpenCV CUDA for frame processing
- [ ] **Player: drag-to-seek** on progress bar (currently click-only)
- [ ] **Player: transcript view** synchronized with current segment
- [ ] **Docker container**: Package all dependencies for reproducible runs

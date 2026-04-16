"""
classifier.py – Segment type classification logic.

Evaluates sequences of scenes to detect inserted ads based on typical ad durations
(15, 30, 45, 60, 90, 120s) and ad-like characteristics (high edit pacing, audio changes).
Everything else is classified as video content.
"""

CONTENT = "video_content"
AD = "ad"


def classify_all_segments(features_list: list[dict], video_duration: float) -> list[dict]:
    """
    Classifies segments from feature vectors.
    Uses Sequence-Level Ad Detection to find standard length commercials.
    """
    n = len(features_list)
    
    # 1. Default to content
    for f in features_list:
        f["segment_type"] = CONTENT
        f["is_content"] = True

    # 2. Find Candidate Ad Blocks
    TARGET_DURATIONS = [15.0, 30.0, 45.0, 60.0, 90.0, 120.0, 150.0, 180.0]
    TOLERANCE = 4.0

    ad_blocks = []

    for i in range(n):
        for j in range(i, n):
            start = features_list[i]["start_seconds"]
            end = features_list[j]["end_seconds"]
            duration = end - start

            if duration > max(TARGET_DURATIONS) + TOLERANCE:
                break
            
            # Is duration close to standard ad block length?
            is_valid_dur = False
            for td in TARGET_DURATIONS:
                if abs(duration - td) <= TOLERANCE:
                    is_valid_dur = True
                    break
            
            if is_valid_dur:
                block = features_list[i:j+1]
                
                # Score heuristics
                cut_density = len(block) / duration  # scenes per second
                avg_silence = sum(s["silence_ratio"] * s["duration_seconds"] for s in block) / duration
                avg_music = sum(s["music_ratio"] * s["duration_seconds"] for s in block) / duration
                has_ad_keyword = any("ad" in s["speech_type_hints"] or "commercial" in s["speech_type_hints"] for s in block)
                
                # Check scene boundaries for black frames or silence (strong ad marker)
                start_scene = block[0]
                end_scene = block[-1]
                boundary_marker = (start_scene["black_frame_ratio"] > 0.05 or start_scene["silence_ratio"] > 0.1 or
                                   end_scene["black_frame_ratio"] > 0.05 or end_scene["silence_ratio"] > 0.1)

                score = 0
                
                # TV ads typically have >1 cut every 5-8 seconds
                if cut_density > 0.15:
                    score += 2
                elif cut_density > 0.08:
                    score += 1
                    
                if avg_music > 0.3:
                    score += 1
                    
                if boundary_marker:
                    score += 1
                    
                if has_ad_keyword:
                    score += 5
                    
                # High motion scenes score bonus (ads are flashy)
                if sum(1 for s in block if not s["is_low_motion"]) > len(block)/2:
                    score += 1

                # If score is good enough, we consider it an ad
                if score >= 3:
                    ad_blocks.append((score, i, j))

    # 3. Resolve overlapping blocks (greedy highest score)
    ad_blocks.sort(key=lambda x: (x[0], x[2]-x[1]), reverse=True)
    
    assigned = [False] * n
    block_index_counter = 1
    for score, i, j in ad_blocks:
        if any(assigned[k] for k in range(i, j+1)):
            continue
            
        for k in range(i, j+1):
            features_list[k]["segment_type"] = AD
            features_list[k]["is_content"] = False
            features_list[k]["ad_block_id"] = block_index_counter
            assigned[k] = True
            
        block_index_counter += 1

    return _merge_adjacent(features_list)


def classify_segment(features: dict, video_duration: float) -> dict:
    """Legacy individual classification (used in tests/fallbacks). Default to content."""
    result = features.copy()
    result.update({"segment_type": CONTENT, "is_content": True})
    return result


def _merge_adjacent(segments: list[dict]) -> list[dict]:
    if not segments:
        return []

    merged = []
    current = segments[0]

    for nxt in segments[1:]:
        can_merge = False
        if nxt["segment_type"] == current["segment_type"]:
            # If they are both ads, they must have the same ad_block_id to merge
            if current["segment_type"] == AD:
                if current.get("ad_block_id") == nxt.get("ad_block_id"):
                    can_merge = True
            else:
                can_merge = True
                
        if can_merge:
            # Merge
            current["end_seconds"] = nxt["end_seconds"]
            current["duration_seconds"] = current["end_seconds"] - current["start_seconds"]
            
            # Re-average visual/audio heuristics roughly
            dur1, dur2 = current["duration_seconds"], nxt["duration_seconds"]
            tot = dur1 + dur2
            
            if "speech_type_hints" in current and "speech_type_hints" in nxt:
                current["speech_type_hints"] = list(set(current["speech_type_hints"] + nxt["speech_type_hints"]))
                
        else:
            merged.append(current)
            current = nxt

    merged.append(current)
    return merged

"""
Custom Video Segmentation Algorithm Template.

Your goal is to parse `features_list`, which contains a timeline of PySceneDetect 
scenes and their multimodal features, and determine which ones are Inserted Ads.

Input:
  features_list: list[dict]. Features of every scene detected in the video.
                 Use print(features_list[0].keys()) to see all multimodal features!
                 Common keys:
                 - duration_seconds
                 - cut_density
                 - music_ratio
                 - speech_ratio
                 - silence_ratio
                 - black_frame_ratio
                 - mean_motion
                 - speech_type_hints (List of keywords matching Ad, Intro, etc)
                 - has_scene_cut
                 
Output:
  Return the exactly same `features_list`, but YOU MUST SET:
  1. feature["segment_type"] = "ad" OR "video_content"
  2. feature["is_content"] = False OR True
  
  Note: This pipeline is specific to detecting Inserted Ads. 
  "video_content" represents everything else (including original video intro/outros).
"""

CONTENT = "video_content"
AD = "ad"

def _merge_adjacent(segments: list[dict]) -> list[dict]:
    """Helper to merge contiguous scenes of the exact same type."""
    if not segments:
        return []

    merged = []
    current = segments[0]

    for nxt in segments[1:]:
        can_merge = False
        if nxt["segment_type"] == current["segment_type"]:
            if current["segment_type"] == AD:
                # Merge ads only if they share an ad_block_id (if you choose to set one)
                if current.get("ad_block_id") == nxt.get("ad_block_id"):
                    can_merge = True
            else:
                can_merge = True
                
        if can_merge:
            current["end_seconds"] = nxt["end_seconds"]
            current["duration_seconds"] = current["end_seconds"] - current["start_seconds"]
        else:
            merged.append(current)
            current = nxt

    merged.append(current)
    return merged


def classify_all_segments(features_list: list[dict], video_duration: float) -> list[dict]:
    """
    IMPLEMENT YOUR CUSTOM LOGIC HERE.
    Must return a list of merged segment dictionaries.
    """
    
    # 1. Default everything to Content
    for f in features_list:
        f["segment_type"] = CONTENT
        f["is_content"] = True

    # 2. Flag your detected Ads 
    # (Hint: Spliced Ads often have a duration block of 15s, 30s, 60s, highly paced 
    # cuts, louder audio, or black frames at their boundary cuts)
    
    for feature in features_list:
        # Example naive algorithm: 
        if "ad" in feature.get("speech_type_hints", []):
             feature["segment_type"] = AD
             feature["is_content"] = False
             feature["ad_block_id"] = 1 # Group sequential Ad scenes via the same ID

    # 3. Merge adjacent scenes to generate final timeline chunks
    return _merge_adjacent(features_list)

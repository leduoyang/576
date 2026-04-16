"""
speech_analyzer.py – Speech transcription and text feature extraction.

Uses OpenAI Whisper (offline) to transcribe audio, then extracts:
- Speech ratio (fraction of time with speech)
- Repeated phrases (recap/boilerplate detection)
- Key word signals (intro, outro, sponsor, etc.)
"""

import re
from collections import Counter
from typing import Optional


# ---------------------------------------------------------------------------
# Transcription
# ---------------------------------------------------------------------------

def transcribe_audio(
    wav_path: str,
    model_name: str = "base",
    language: Optional[str] = None,
) -> list[dict]:
    """
    Run Whisper transcription on a WAV file.
    Returns list of {start, end, text} dicts (Whisper segments).
    Falls back to empty list if Whisper not installed.
    """
    try:
        import whisper
        model = whisper.load_model(model_name)
        result = model.transcribe(
            wav_path,
            language=language,
            verbose=False,
            word_timestamps=False,
        )
        return result.get("segments", [])
    except ImportError:
        print("[speech_analyzer] Whisper not installed – skipping transcription.")
        return []
    except Exception as e:
        print(f"[speech_analyzer] Whisper transcription failed: {e}")
        return []


# ---------------------------------------------------------------------------
# Feature extraction from transcript
# ---------------------------------------------------------------------------

# Keyword signals for non-content detection
_NON_CONTENT_KEYWORDS = {
    "intro":       ["welcome to", "today we're", "in today's episode", "i'm your host",
                    "thank you for", "don't forget to subscribe", "hit the bell"],
    "outro":       ["that's all for today", "see you next time", "thanks for watching",
                    "like and subscribe", "don't forget to like", "until next time",
                    "goodbye", "see you in the next"],
    "ad":          ["sponsored by", "this video is sponsored", "brought to you by",
                    "use code", "discount code", "promo code", "check the link below",
                    "limited time offer", "click the link", "affiliate"],
    "recap":       ["as i mentioned", "as we discussed", "in the previous episode",
                    "last time we", "to recap", "in summary", "to summarize",
                    "in the last video"],
    "transition":  ["coming up", "in the next section", "moving on", "let's talk about"],
}

_CONTENT_KEYWORDS = [
    "so", "because", "therefore", "however", "for example", "let me explain",
    "the key point is", "importantly",
]


def analyze_transcript_segment(
    transcript_segments: list[dict],
    start_sec: float,
    end_sec: float,
) -> dict:
    """
    Aggregate transcript features for segment [start_sec, end_sec).
    Returns signals useful for classification.
    """
    seg_segs = [
        s for s in transcript_segments
        if s.get("start", 0) < end_sec and s.get("end", 0) > start_sec
    ]

    if not seg_segs:
        return {
            "speech_ratio": 0.0,
            "word_count": 0,
            "text": "",
            "detected_type_hints": [],
            "has_no_speech": True,
            "is_repeat_phrase": False,
        }

    # Compute speech ratio
    segment_duration = end_sec - start_sec
    speech_duration = sum(
        min(s.get("end", 0), end_sec) - max(s.get("start", 0), start_sec)
        for s in seg_segs
    )
    speech_ratio = min(1.0, speech_duration / max(segment_duration, 1e-6))

    full_text = " ".join(s.get("text", "") for s in seg_segs).strip().lower()
    word_count = len(full_text.split())

    # Keyword matching
    detected_hints = []
    for hint_type, keywords in _NON_CONTENT_KEYWORDS.items():
        if any(kw in full_text for kw in keywords):
            detected_hints.append(hint_type)

    return {
        "speech_ratio": speech_ratio,
        "word_count": word_count,
        "text": full_text[:500],  # truncate for storage
        "detected_type_hints": detected_hints,
        "has_no_speech": speech_ratio < 0.1,
        "is_repeat_phrase": "recap" in detected_hints,
    }


def detect_repeated_boilerplate(
    transcript_segments: list[dict],
    n_gram_size: int = 5,
    repeat_threshold: int = 2,
) -> set[str]:
    """
    Find n-gram phrases repeated more than `repeat_threshold` times.
    These are likely boilerplate / recap / channel promotion.
    """
    all_words = []
    for s in transcript_segments:
        words = re.findall(r"\b\w+\b", s.get("text", "").lower())
        all_words.extend(words)

    ngrams = [
        " ".join(all_words[i : i + n_gram_size])
        for i in range(len(all_words) - n_gram_size + 1)
    ]
    counts = Counter(ngrams)
    return {ng for ng, cnt in counts.items() if cnt >= repeat_threshold}

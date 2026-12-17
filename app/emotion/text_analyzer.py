"""Text emotion analysis.

The model is trained by ``scripts/train_text_model.py`` on GoEmotions (58k Reddit comments, grouped into seven
moods) and saved next to this file. Its measured scores are in ``docs/text_model_metrics.json``.
If the model file is missing, a small keyword fallback keeps the app usable and says so in ``method``.
"""
from __future__ import annotations

import logging
import re
from pathlib import Path

import joblib

logger = logging.getLogger(__name__)

MODEL_PATH = Path(__file__).with_name("text_model.joblib")
MOODS = ["happy", "sad", "angry", "fear", "surprise", "disgust", "neutral"]

# A lone emotion word is unambiguous, so it is answered directly rather than guessed.
SINGLE_WORDS = {
    "happy": "happy", "joy": "happy", "joyful": "happy", "glad": "happy",
    "sad": "sad", "unhappy": "sad", "down": "sad",
    "angry": "angry", "mad": "angry", "furious": "angry",
    "surprise": "surprise", "surprised": "surprise", "shocked": "surprise",
    "fear": "fear", "scared": "fear", "afraid": "fear", "anxious": "fear",
    "disgust": "disgust", "disgusted": "disgust", "gross": "disgust",
    "neutral": "neutral", "okay": "neutral", "fine": "neutral",
}

KEYWORDS = {
    "happy": ("happy", "joy", "love", "amazing", "great", "wonderful", "excited"),
    "sad": ("sad", "terrible", "disappointed", "unhappy", "lonely", "miss"),
    "angry": ("angry", "mad", "hate", "frustrated", "annoyed"),
    "surprise": ("surprise", "wow", "unbelievable", "shocked"),
    "fear": ("scared", "fear", "frightening", "afraid", "nervous", "worried"),
    "disgust": ("disgust", "gross", "nasty"),
}


def _one_hot(mood: str) -> dict[str, float]:
    return {m: (1.0 if m == mood else 0.0) for m in MOODS}


class TextEmotionAnalyzer:
    def __init__(self, model_path: Path = MODEL_PATH):
        self.emotions = MOODS
        self.model = None
        try:
            bundle = joblib.load(model_path)
            self.model = bundle["pipeline"]
        except FileNotFoundError:
            logger.warning("Text model not found at %s; using keyword fallback. Run scripts/train_text_model.py",
                           model_path)

    def analyze_text_emotion(self, text: str) -> dict:
        text = (text or "").strip()
        if not text:
            return {"emotion": "neutral", "confidence": 1.0, "all_emotions": _one_hot("neutral"), "method": "empty"}

        word = re.sub(r"[^a-z]+", "", text.lower())
        if word in SINGLE_WORDS:
            mood = SINGLE_WORDS[word]
            return {"emotion": mood, "confidence": 1.0, "all_emotions": _one_hot(mood), "method": "single_word"}

        if self.model is not None:
            probs = self.model.predict_proba([text])[0]
            by_class = {str(c): float(p) for c, p in zip(self.model.classes_, probs, strict=False)}
            all_emotions = {m: round(by_class.get(m, 0.0), 4) for m in MOODS}
            mood = max(all_emotions, key=all_emotions.get)
            return {"emotion": mood, "confidence": all_emotions[mood], "all_emotions": all_emotions, "method": "model"}

        lowered = text.lower()
        hits = {m: sum(k in lowered for k in words) for m, words in KEYWORDS.items()}
        mood, count = max(hits.items(), key=lambda kv: kv[1])
        if count == 0:
            mood = "neutral"
        return {"emotion": mood, "confidence": 0.5, "all_emotions": _one_hot(mood), "method": "keywords"}

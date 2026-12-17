import json
from pathlib import Path

import pytest

from app.emotion.text_analyzer import MODEL_PATH, MOODS, TextEmotionAnalyzer

ROOT = Path(__file__).resolve().parents[1]
needs_model = pytest.mark.skipif(not MODEL_PATH.exists(), reason="run scripts/train_text_model.py first")


@pytest.fixture(scope="module")
def analyzer():
    return TextEmotionAnalyzer()


@needs_model
@pytest.mark.parametrize("text, mood", [
    ("I just got the job, I can't stop smiling!", "happy"),
    ("My dog died this morning and the house feels empty.", "sad"),
    ("Stop lying to me, I'm so done with your excuses.", "angry"),
    ("I'm really nervous about the surgery tomorrow.", "fear"),
])
def test_clear_sentences(analyzer, text, mood):
    result = analyzer.analyze_text_emotion(text)
    assert result["method"] == "model"
    assert result["emotion"] == mood


@needs_model
def test_probabilities_cover_every_mood_and_sum_to_one(analyzer):
    result = analyzer.analyze_text_emotion("Honestly not sure how I feel about the new office.")
    assert set(result["all_emotions"]) == set(MOODS)
    assert abs(sum(result["all_emotions"].values()) - 1.0) < 0.01
    assert result["confidence"] == max(result["all_emotions"].values())


def test_single_word_is_answered_directly(analyzer):
    assert analyzer.analyze_text_emotion("  Scared!! ")["emotion"] == "fear"
    assert analyzer.analyze_text_emotion("gross")["emotion"] == "disgust"


def test_empty_text_is_neutral(analyzer):
    assert analyzer.analyze_text_emotion("   ") == {
        "emotion": "neutral", "confidence": 1.0, "all_emotions": {m: float(m == "neutral") for m in MOODS},
        "method": "empty"}


def test_keyword_fallback_when_model_missing(tmp_path):
    fallback = TextEmotionAnalyzer(model_path=tmp_path / "missing.joblib")
    assert fallback.model is None
    result = fallback.analyze_text_emotion("I am so worried and nervous")
    assert (result["emotion"], result["method"]) == ("fear", "keywords")
    assert fallback.analyze_text_emotion("the bus was on time")["emotion"] == "neutral"


@needs_model
def test_recorded_metrics_beat_the_old_model():
    metrics = json.loads((ROOT / "docs" / "text_model_metrics.json").read_text(encoding="utf-8"))
    ours = metrics["test"]["macro_f1"]
    assert ours > metrics["baselines_on_test"]["previous_16_sentence_model"]["macro_f1"]
    assert ours > metrics["baselines_on_test"]["majority_class"]["macro_f1"]

"""Train the text emotion model on GoEmotions and record how well it does.

GoEmotions (Demszky et al., 2020, Apache-2.0) is 58k Reddit comments labelled with 27 emotions plus neutral.
Google publishes a mapping from those 27 onto Ekman's six basic emotions; this script uses it to get the seven
moods the app works with:

    joy -> happy, sadness -> sad, anger -> angry, fear, surprise, disgust, neutral

Comments whose labels map to more than one mood are dropped, so every example has one clear answer.
The regularisation strength is chosen on the dev split; the test split is scored once, at the end.

Usage:
    python scripts/train_text_model.py            # downloads the data if needed, trains, writes the model
"""
from __future__ import annotations

import csv
import json
import sys
import time
import urllib.request
from pathlib import Path

import joblib
import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.pipeline import FeatureUnion, Pipeline

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "goemotions"
MODEL_PATH = ROOT / "app" / "emotion" / "text_model.joblib"
METRICS_PATH = ROOT / "docs" / "text_model_metrics.json"
SOURCE = "https://raw.githubusercontent.com/google-research/google-research/master/goemotions/data"
FILES = ("train.tsv", "dev.tsv", "test.tsv", "emotions.txt", "ekman_mapping.json")

EKMAN_TO_MOOD = {"joy": "happy", "sadness": "sad", "anger": "angry", "fear": "fear",
                 "surprise": "surprise", "disgust": "disgust", "neutral": "neutral"}
MOODS = ["happy", "sad", "angry", "fear", "surprise", "disgust", "neutral"]


def download() -> None:
    DATA.mkdir(parents=True, exist_ok=True)
    for name in FILES:
        target = DATA / name
        if not target.exists():
            print(f"downloading {name}")
            urllib.request.urlretrieve(f"{SOURCE}/{name}", target)


def label_map() -> dict[int, str]:
    names = (DATA / "emotions.txt").read_text(encoding="utf-8").split()
    ekman = json.loads((DATA / "ekman_mapping.json").read_text(encoding="utf-8"))
    fine_to_ekman = {fine: group for group, fines in ekman.items() for fine in fines}
    fine_to_ekman["neutral"] = "neutral"
    return {i: EKMAN_TO_MOOD[fine_to_ekman[name]] for i, name in enumerate(names)}


def load(split: str, ids_to_mood: dict[int, str]) -> tuple[list[str], list[str], int]:
    texts, labels, dropped = [], [], 0
    with open(DATA / f"{split}.tsv", encoding="utf-8", newline="") as fh:
        for text, ids, _ in csv.reader(fh, delimiter="\t", quoting=csv.QUOTE_NONE):
            moods = {ids_to_mood[int(i)] for i in ids.split(",")}
            if len(moods) != 1:
                dropped += 1
                continue
            texts.append(text)
            labels.append(moods.pop())
    return texts, labels, dropped


def build(c: float) -> Pipeline:
    features = FeatureUnion([
        ("words", TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=40000, sublinear_tf=True)),
        ("chars", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=3, max_features=40000,
                                  sublinear_tf=True)),
    ])
    clf = LogisticRegression(C=c, max_iter=2000, class_weight="balanced")
    return Pipeline([("features", features), ("clf", clf)])


def old_toy_model() -> Pipeline:
    """The model the app shipped with before: trained on 16 hand-written sentences."""
    texts = ["I'm so happy today!", "This is amazing!", "I love this!", "I feel so sad", "This is terrible",
             "I'm disappointed", "I'm angry about this", "This makes me mad", "I hate this",
             "Wow that's surprising!", "I can't believe it!", "I'm scared", "This is frightening",
             "It's okay", "Nothing special", "Regular day"]
    labels = ["happy"] * 3 + ["sad"] * 3 + ["angry"] * 3 + ["surprise"] * 2 + ["fear"] * 2 + ["neutral"] * 3
    model = Pipeline([("tfidf", TfidfVectorizer(max_features=1000, stop_words="english", ngram_range=(1, 2))),
                      ("clf", LogisticRegression(max_iter=1000))])
    return model.fit(texts, labels)


def scores(y_true: list[str], y_pred) -> dict[str, float]:
    return {"accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
            "macro_f1": round(float(f1_score(y_true, y_pred, labels=MOODS, average="macro", zero_division=0)), 4)}


def main() -> int:
    download()
    ids_to_mood = label_map()
    (x_tr, y_tr, d_tr), (x_dev, y_dev, d_dev), (x_te, y_te, d_te) = (
        load(s, ids_to_mood) for s in ("train", "dev", "test"))
    print(f"train {len(x_tr)} (dropped {d_tr} mixed) | dev {len(x_dev)} | test {len(x_te)}")

    best_c, best_f1 = None, -1.0
    for c in (0.5, 1.0, 2.0, 4.0, 8.0):
        f1 = scores(y_dev, build(c).fit(x_tr, y_tr).predict(x_dev))["macro_f1"]
        print(f"  C={c:<4} dev macro-F1 {f1:.4f}")
        if f1 > best_f1:
            best_c, best_f1 = c, f1

    started = time.perf_counter()
    model = build(best_c).fit(x_tr + x_dev, y_tr + y_dev)
    train_seconds = time.perf_counter() - started
    y_pred = model.predict(x_te)

    baselines = {
        "majority_class": scores(y_te, DummyClassifier(strategy="most_frequent").fit(x_tr, y_tr).predict(x_te)),
        "previous_16_sentence_model": scores(y_te, old_toy_model().predict(x_te)),
    }
    report = classification_report(y_te, y_pred, labels=MOODS, output_dict=True, zero_division=0)
    metrics = {
        "dataset": "GoEmotions (Demszky et al., 2020), Ekman grouping, single-mood comments only",
        "split_sizes": {"train": len(x_tr), "dev": len(x_dev), "test": len(x_te)},
        "dropped_mixed_label": {"train": d_tr, "dev": d_dev, "test": d_te},
        "chosen_C": best_c,
        "dev_macro_f1": best_f1,
        "test": scores(y_te, y_pred),
        "baselines_on_test": baselines,
        "per_class_test": {m: {k: round(float(report[m][k]), 4) for k in ("precision", "recall", "f1-score", "support")}
                           for m in MOODS},
        "confusion_matrix_labels": MOODS,
        "confusion_matrix": confusion_matrix(y_te, y_pred, labels=MOODS).tolist(),
        "train_seconds": round(train_seconds, 1),
        "versions": {"scikit-learn": __import__("sklearn").__version__, "numpy": np.__version__},
    }
    METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
    METRICS_PATH.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    joblib.dump({"pipeline": model, "moods": MOODS, "chosen_C": best_c}, MODEL_PATH, compress=3)
    print(json.dumps({"test": metrics["test"], "baselines": baselines}, indent=2))
    print(f"model -> {MODEL_PATH.relative_to(ROOT)} ({MODEL_PATH.stat().st_size / 1e6:.1f} MB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())

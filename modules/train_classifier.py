"""
train_classifier.py — Train a lightweight, multilingual TF-IDF +
LogisticRegression classifier for DocClassifier.

Features:
  - Word n-grams (1, 2) for English & whitespace-delimited tokens/phrases
  - Character n-grams (3, 5) within word boundaries for Indic agglutination,
    morphological variants, plurals, and unseen inflections

Reports 5-fold stratified cross-validation metrics on the prose training
corpus ONLY (no synthetic keyword bags in CV folds), then fits the final
model on the prose corpus plus small keyword-bag samples from
data/keywords_multilingual.json for broad vocabulary coverage, and saves
the pipeline to data/model.joblib.

Run:
  python -m modules.train_classifier
"""
from __future__ import annotations

import json
import random
import re
import unicodedata
from pathlib import Path

import joblib
from sklearn.ensemble import VotingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import FeatureUnion, Pipeline

from config import BASE_DIR, CATEGORIES, KEYWORDS_PATH

TRAIN_CORPUS_PATH = BASE_DIR / "data" / "train_corpus.json"
MODEL_PATH = BASE_DIR / "data" / "model.joblib"
BENCHMARK_PATH = BASE_DIR / "data" / "benchmark_dataset.json"

_TOPIC_CATEGORIES = [c for c in CATEGORIES if c != "general"]


def normalize_text(text: str) -> str:
    """Unicode NFC normalization + strip Indic nukta/ZWNJ/ZWJ + lowercase."""
    text = unicodedata.normalize("NFC", text or "")
    text = text.replace("\u093c", "").replace("\u200c", "").replace("\u200d", "")
    text = re.sub(r"\s+", " ", text).strip().lower()
    return text


def build_pipeline() -> Pipeline:
    features = FeatureUnion([
        (
            "word",
            TfidfVectorizer(
                ngram_range=(1, 2),
                sublinear_tf=True,
                min_df=1,
                max_features=25000,
                token_pattern=r"(?u)\b[\w\u0900-\u0D7F][\w\u0900-\u0D7F\-/]+\b",
            ),
        ),
        (
            "char",
            TfidfVectorizer(
                analyzer="char_wb",
                ngram_range=(3, 5),
                sublinear_tf=True,
                min_df=2,
                max_features=35000,
            ),
        ),
    ])
    clf = VotingClassifier(
        estimators=[
            ("lr", LogisticRegression(C=3.0, max_iter=1000, class_weight="balanced", random_state=42)),
            ("cnb", ComplementNB(alpha=0.35)),
        ],
        voting="soft",
        weights=[1.0, 1.4],
    )
    return Pipeline([("features", features), ("clf", clf)])


def _build_keyword_bags(seed: int = 42, bags_per_lang_cat: int = 8, bag_size: int = 10):
    """Create small, non-overlapping keyword-bag mini-docs from
    keywords_multilingual.json so the ML model covers the full curated
    multilingual vocabulary in addition to prose training samples."""
    rng = random.Random(seed)
    with open(KEYWORDS_PATH, encoding="utf-8-sig") as f:
        keywords = json.load(f)

    texts, labels = [], []
    for lang, cat_map in keywords.items():
        for cat in _TOPIC_CATEGORIES:
            words = list(cat_map.get(cat, []))
            if not words:
                continue
            for _ in range(bags_per_lang_cat):
                k = min(bag_size, len(words))
                sample = rng.sample(words, k)
                texts.append(normalize_text(" ".join(sample)))
                labels.append(cat)
    return texts, labels


def _verify_no_leakage(train_texts: list[str]) -> int:
    if not BENCHMARK_PATH.exists():
        return 0
    with open(BENCHMARK_PATH, encoding="utf-8") as f:
        bench = json.load(f)
    train_set = {normalize_text(t) for t in train_texts}
    overlap = sum(1 for row in bench if normalize_text(row["text"]) in train_set)
    return overlap


def train() -> dict:
    with open(TRAIN_CORPUS_PATH, encoding="utf-8") as f:
        corpus = json.load(f)

    prose_texts = [normalize_text(r["text"]) for r in corpus]
    prose_labels = [r["label"] for r in corpus]

    overlap = _verify_no_leakage(prose_texts)
    if overlap > 0:
        raise ValueError(f"Data leakage detected: {overlap} benchmark docs found in train_corpus.json!")

    # 1. Honest 5-fold stratified CV on prose docs ONLY
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_preds = cross_val_predict(build_pipeline(), prose_texts, prose_labels, cv=skf)
    cv_metrics = {
        "samples": len(prose_texts),
        "accuracy": round(float(accuracy_score(prose_labels, cv_preds)), 4),
        "precision_macro": round(float(precision_score(prose_labels, cv_preds, average="macro", zero_division=0)), 4),
        "recall_macro": round(float(recall_score(prose_labels, cv_preds, average="macro", zero_division=0)), 4),
        "f1_macro": round(float(f1_score(prose_labels, cv_preds, average="macro", zero_division=0)), 4),
    }

    print("=== 5-Fold Stratified Cross-Validation (prose train_corpus only) ===")
    print(f"Samples          : {cv_metrics['samples']}")
    print(f"Accuracy         : {cv_metrics['accuracy']*100:.2f}%")
    print(f"Precision (macro): {cv_metrics['precision_macro']*100:.2f}%")
    print(f"Recall (macro)   : {cv_metrics['recall_macro']*100:.2f}%")
    print(f"F1 Score (macro) : {cv_metrics['f1_macro']*100:.2f}%")

    # 2. Fit final model on prose docs + modest keyword-bag augmentation
    bag_texts, bag_labels = _build_keyword_bags()
    all_texts = prose_texts + bag_texts
    all_labels = prose_labels + bag_labels

    # Upweight prose docs slightly relative to synthetic keyword bags
    sample_weights = [2.0] * len(prose_texts) + [0.6] * len(bag_texts)

    pipe = build_pipeline()
    pipe.fit(all_texts, all_labels, clf__sample_weight=sample_weights)

    payload = {
        "pipeline": pipe,
        "classes": list(pipe.named_steps["clf"].classes_),
        "cv_metrics": cv_metrics,
        "train_prose_count": len(prose_texts),
        "train_bag_count": len(bag_texts),
    }
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(payload, MODEL_PATH)
    print(f"\nSaved model to {MODEL_PATH} ({MODEL_PATH.stat().st_size / 1024:.1f} KB)")
    return cv_metrics


if __name__ == "__main__":
    train()

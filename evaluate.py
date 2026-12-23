"""
evaluate.py — Evaluate DocClassifier on the held-out multilingual benchmark.

Computes:
  - Overall Accuracy
  - Macro & Weighted Precision, Recall, F1 Score
  - Per-category Precision, Recall, F1, Support
  - Per-language Accuracy & Macro F1
  - Confusion matrix
  - Misclassified examples for error analysis

Saves full results to data/evaluation_report.json.
"""
from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from config import CATEGORIES
from modules.classifier import classify_document

BENCHMARK_PATH = Path(__file__).resolve().parent / "data" / "benchmark_dataset.json"
REPORT_PATH = Path(__file__).resolve().parent / "data" / "evaluation_report.json"
LABELS = list(CATEGORIES.keys())


def evaluate(mode: str = "keyword", save_report: bool = True, tag: str = "current") -> dict:
    with open(BENCHMARK_PATH, encoding="utf-8") as f:
        dataset = json.load(f)

    y_true = []
    y_pred = []
    langs = []
    errors = []

    for row in dataset:
        pred = classify_document(row["text"], mode=mode)
        y_true.append(row["label"])
        y_pred.append(pred["category"])
        langs.append(row["lang"])
        if pred["category"] != row["label"]:
            errors.append({
                "id": row["id"],
                "lang": row["lang"],
                "true": row["label"],
                "pred": pred["category"],
                "confidence": round(pred["confidence"], 3),
                "mode_used": pred.get("mode_used", mode),
                "is_multi_field": pred.get("is_multi_field", False),
                "snippet": row["text"][:110],
            })

    acc = accuracy_score(y_true, y_pred)
    prec_macro = precision_score(y_true, y_pred, labels=LABELS, average="macro", zero_division=0)
    rec_macro = recall_score(y_true, y_pred, labels=LABELS, average="macro", zero_division=0)
    f1_macro = f1_score(y_true, y_pred, labels=LABELS, average="macro", zero_division=0)

    prec_weighted = precision_score(y_true, y_pred, labels=LABELS, average="weighted", zero_division=0)
    rec_weighted = recall_score(y_true, y_pred, labels=LABELS, average="weighted", zero_division=0)
    f1_weighted = f1_score(y_true, y_pred, labels=LABELS, average="weighted", zero_division=0)

    report_dict = classification_report(
        y_true, y_pred, labels=LABELS, output_dict=True, zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=LABELS)

    by_lang = defaultdict(lambda: {"y_true": [], "y_pred": []})
    for yt, yp, lg in zip(y_true, y_pred, langs):
        by_lang[lg]["y_true"].append(yt)
        by_lang[lg]["y_pred"].append(yp)

    lang_metrics = {}
    for lg in sorted(by_lang):
        lt, lp = by_lang[lg]["y_true"], by_lang[lg]["y_pred"]
        lang_metrics[lg] = {
            "count": len(lt),
            "correct": sum(a == b for a, b in zip(lt, lp)),
            "accuracy": round(accuracy_score(lt, lp), 4),
            "f1_macro": round(f1_score(lt, lp, average="macro", zero_division=0), 4),
        }

    summary = {
        "tag": tag,
        "mode": mode,
        "total_samples": len(dataset),
        "correct": sum(a == b for a, b in zip(y_true, y_pred)),
        "accuracy": round(acc, 4),
        "precision_macro": round(prec_macro, 4),
        "recall_macro": round(rec_macro, 4),
        "f1_macro": round(f1_macro, 4),
        "precision_weighted": round(prec_weighted, 4),
        "recall_weighted": round(rec_weighted, 4),
        "f1_weighted": round(f1_weighted, 4),
        "per_class": {
            lbl: {
                "precision": round(report_dict[lbl]["precision"], 4),
                "recall": round(report_dict[lbl]["recall"], 4),
                "f1": round(report_dict[lbl]["f1-score"], 4),
                "support": int(report_dict[lbl]["support"]),
            }
            for lbl in LABELS
        },
        "per_language": lang_metrics,
        "confusion_matrix": {"labels": LABELS, "matrix": cm.tolist()},
        "errors": errors,
    }

    print(f"=== Evaluation ({tag} | mode={mode} | n={len(dataset)}) ===")
    print(f"Accuracy          : {acc * 100:.2f}% ({summary['correct']}/{len(dataset)})")
    print(f"Precision (macro) : {prec_macro * 100:.2f}%")
    print(f"Recall (macro)    : {rec_macro * 100:.2f}%")
    print(f"F1 Score (macro)  : {f1_macro * 100:.2f}%")
    print(f"Precision (wtd)   : {prec_weighted * 100:.2f}%")
    print(f"Recall (wtd)      : {rec_weighted * 100:.2f}%")
    print(f"F1 Score (wtd)    : {f1_weighted * 100:.2f}%")
    print()
    print("Per-category:")
    for lbl in LABELS:
        m = summary["per_class"][lbl]
        print(f"  {lbl:11s}  P={m['precision']*100:5.1f}%  R={m['recall']*100:5.1f}%  F1={m['f1']*100:5.1f}%  n={m['support']}")
    print()
    print("Per-language:")
    for lg, m in lang_metrics.items():
        print(f"  {lg:4s}  Acc={m['accuracy']*100:5.1f}% ({m['correct']}/{m['count']})  F1(macro)={m['f1_macro']*100:5.1f}%")
    print()
    print(f"Confusion Matrix (rows=true, cols=pred) {LABELS}:")
    for lbl, row in zip(LABELS, cm):
        print(f"  {lbl:11s} {row.tolist()}")
    print()
    print(f"Errors ({len(errors)}):")
    for e in errors[:25]:
        print(f"  [{e['id']}] {e['lang']} true={e['true']} pred={e['pred']} conf={e['confidence']} multi={e['is_multi_field']} | {e['snippet']}")

    if save_report:
        with open(REPORT_PATH, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)
    return summary


if __name__ == "__main__":
    evaluate()

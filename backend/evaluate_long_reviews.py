"""Evaluate the saved model on an independent, full-review test split.

This is test-only data. Do not use its labels to tune the model and then report
these scores as an unbiased final test.
"""
import json
from pathlib import Path
import urllib.request

import numpy as np
import pandas as pd
import pyarrow.ipc as ipc
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from backend.predict import load_artifacts, predict_texts
from backend.preprocessing import clean_text
from backend.train import LABELS

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data/raw/edurabsa_test.arrow"
DATA_URL = (
    "https://huggingface.co/datasets/yhua219/EduRABSA_SA/resolve/main/"
    "test/data-00000-of-00001.arrow?download=true"
)
REPORT_PATH = ROOT / "models/edurabsa_full_review_evaluation.json"


def load_dataset():
    DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    if not DATA_PATH.exists() or DATA_PATH.stat().st_size < 10_000:
        print("Downloading the EduRABSA full-review test split...")
        try:
            DATA_PATH.unlink(missing_ok=True)
            urllib.request.urlretrieve(DATA_URL, DATA_PATH)
        except Exception as exc:
            DATA_PATH.unlink(missing_ok=True)
            raise RuntimeError("Could not download the public test split; check network access.") from exc
    with DATA_PATH.open("rb") as stream:
        frame = ipc.open_stream(stream).read_all().to_pandas()
    required = {"task_type", "text", "output"}
    if not required.issubset(frame.columns):
        raise ValueError(f"Expected dataset columns: {', '.join(sorted(required))}")
    frame["label"] = frame["output"].astype(str).str.lower().str.strip()
    invalid = int((~frame["label"].isin(LABELS)).sum())
    frame = frame[(frame["task_type"] == "sentiment analysis") &
                  frame["text"].notna() & frame["label"].isin(LABELS)].copy()
    if frame.empty:
        raise ValueError("No valid labeled review records were found.")
    frame["word_count"] = frame["text"].map(lambda value: len(str(value).split()))
    frame.attrs["invalid_label_rows_excluded"] = invalid
    return frame


def evaluate_frame(frame, bundle):
    texts = frame["text"].map(clean_text).tolist()
    sentence_results = predict_texts(frame["text"].astype(str).tolist(), bundle)
    predictions = np.asarray([label if label is not None else "__unknown__"
                              for label, _ in sentence_results])
    confidences = np.asarray([confidence if confidence is not None else 0.0
                              for _, confidence in sentence_results])
    recognized = predictions != "__unknown__"
    # Keep the original whole-review inference as an explicit comparator.
    whole_features = bundle["vectorizer"].transform(texts)
    whole_recognized = whole_features.getnnz(axis=1) > 0
    whole_predictions = bundle["model"].predict(whole_features)
    labels = frame["label"].to_numpy()
    word_counts = frame["word_count"].to_numpy()
    result = {
        "benchmark": "EduRABSA_SA official full-review test split; external evaluation only",
        "source": "https://huggingface.co/datasets/yhua219/EduRABSA_SA",
        "license_note": (
            "Hugging Face metadata states CC BY-NC-4.0; the original repository states "
            "CC BY-NC-SA 4.0. Used only for local evaluation; check terms before redistribution or commercial use."
        ),
        "training_use": False,
        "prediction_strategy": "unweighted mean of sentence-level class probabilities",
        "test_status": "diagnostic; official test scores were inspected before this strategy was selected",
        "rows": int(len(frame)),
        "invalid_label_rows_excluded": int(frame.attrs.get("invalid_label_rows_excluded", 0)),
        "label_counts": {str(label): int(count) for label, count in frame["label"].value_counts().items()},
        "mean_words": float(word_counts.mean()),
        "median_words": float(np.median(word_counts)),
        "recognized_feature_rate": float(recognized.mean()),
        "whole_review_baseline": {
            "recognized_feature_rate": float(whole_recognized.mean()),
            "accuracy": float(accuracy_score(labels, whole_predictions)),
            "confusion_matrix": confusion_matrix(labels, whole_predictions, labels=LABELS).tolist(),
            "classification_report": classification_report(
                labels, whole_predictions, labels=LABELS, output_dict=True, zero_division=0
            ),
        },
        "accuracy": float(accuracy_score(labels, predictions)),
        "confusion_matrix": confusion_matrix(labels, predictions, labels=LABELS).tolist(),
        "classification_report": classification_report(
            labels, predictions, labels=LABELS, output_dict=True, zero_division=0
        ),
    }
    result["length_buckets"] = {}
    buckets = [
        ("under_20_words", word_counts < 20),
        ("20_to_49_words", (word_counts >= 20) & (word_counts < 50)),
        ("50_to_99_words", (word_counts >= 50) & (word_counts < 100)),
        ("100_plus_words", word_counts >= 100),
    ]
    for name, mask in buckets:
        if mask.any():
            summary = classification_report(
                labels[mask], predictions[mask], labels=LABELS, output_dict=True, zero_division=0
            )
            result["length_buckets"][name] = {
                "rows": int(mask.sum()),
                "accuracy": float(accuracy_score(labels[mask], predictions[mask])),
                "macro_f1": float(summary["macro avg"]["f1-score"]),
            }
    if hasattr(bundle["model"], "predict_proba"):
        confidence = confidences
        correct = (predictions == labels).astype(float)
        calibration_error = 0.0
        calibration_bins = []
        for lower in np.linspace(0, 0.9, 10):
            upper = lower + 0.1
            mask = (confidence >= lower) & (confidence < upper if upper < 1 else confidence <= upper)
            if mask.any():
                mean_confidence = float(confidence[mask].mean())
                accuracy = float(correct[mask].mean())
                calibration_error += float(mask.mean()) * abs(mean_confidence - accuracy)
                calibration_bins.append({
                    "lower": float(lower), "upper": float(upper), "count": int(mask.sum()),
                    "mean_confidence": mean_confidence, "accuracy": accuracy,
                })
        result["top_label_expected_calibration_error_10_bins"] = float(calibration_error)
        result["confidence_bins"] = calibration_bins
    return result


def main():
    frame = load_dataset()
    bundle = load_artifacts()
    report = evaluate_frame(frame, bundle)
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    overall = report["classification_report"]["macro avg"]["f1-score"]
    print(json.dumps({
        "rows": report["rows"], "accuracy": report["accuracy"], "macro_f1": overall,
        "class_f1": {label: report["classification_report"][label]["f1-score"] for label in LABELS},
        "length_buckets": report["length_buckets"],
        "report": str(REPORT_PATH.relative_to(ROOT)),
    }, indent=2))


if __name__ == "__main__":
    main()

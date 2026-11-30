"""Summarize actual model prediction labels."""
import pandas as pd

LABELS = ("positive", "negative", "neutral")


def summarize(predictions):
    counts = predictions.value_counts().reindex(LABELS, fill_value=0)
    total = int(counts.sum())
    return {"total": total,
            "counts": {label: int(counts[label]) for label in LABELS},
            "percentages": {label: (float(counts[label] / total * 100) if total else 0.0)
                            for label in LABELS}}

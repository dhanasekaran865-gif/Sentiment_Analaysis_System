"""Compare text models on broad sentiment data and retain a separate airline benchmark."""
import json
from pathlib import Path
import urllib.request

import joblib
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from backend.evaluation import evaluate
from backend.feature_extraction import build_vectorizer, build_word_char_features
from backend.preprocessing import clean_text
from backend.predict import ARTIFACT_VERSION

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data/raw/sentiment_merged"
AIRLINE_PATH = ROOT / "data/raw/Tweets.csv"
DATA_URL = "https://huggingface.co/datasets/jbeno/sentiment_merged/resolve/main/{}.csv?download=true"
SPLITS = ("train_all", "val_all", "test_all")
LABELS = ["negative", "neutral", "positive"]


def get_split(name):
    """Download one publisher-provided split and normalize its expected columns."""
    if name not in SPLITS:
        raise ValueError(f"Unsupported split: {name}")
    path = DATA_DIR / f"{name}.csv"
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        print(f"Downloading general-domain sentiment {name} split...")
        try:
            urllib.request.urlretrieve(DATA_URL.format(name), path)
        except Exception as exc:
            path.unlink(missing_ok=True)
            raise RuntimeError(
                "Could not download the general sentiment dataset. Check your internet connection "
                "and retry training."
            ) from exc
    frame = pd.read_csv(path)
    if not {"sentence", "label"}.issubset(frame.columns):
        raise ValueError(f"{path} must contain 'sentence' and 'label' columns.")
    columns = ["sentence", "label"] + (["source"] if "source" in frame.columns else [])
    frame = frame[columns].dropna(subset=["sentence", "label"])
    frame["text"] = frame["sentence"].map(clean_text)
    frame["label"] = frame["label"].astype(str).str.lower().str.strip()
    frame = frame[(frame.text.str.len() > 0) & frame.label.isin(LABELS)]
    return frame[["text", "label"] + (["source"] if "source" in frame.columns else [])].drop_duplicates(
        subset=["text", "label"]
    )


def make_models():
    return {
        "Multinomial Naive Bayes": MultinomialNB(),
        "Logistic Regression": LogisticRegression(max_iter=1800, class_weight="balanced"),
        "Linear SVM (calibrated)": CalibratedClassifierCV(
            LinearSVC(class_weight="balanced", random_state=42), cv=3
        ),
    }


def prepare_splits():
    train = get_split("train_all")
    validation = get_split("val_all")
    test = get_split("test_all")
    # Guard against accidental duplicates crossing the source-defined split boundaries.
    train_texts = set(train.text)
    validation = validation[~validation.text.isin(train_texts)]
    seen = train_texts | set(validation.text)
    test = test[~test.text.isin(seen)]
    for name, frame in (("train", train), ("validation", validation), ("test", test)):
        if frame.empty or set(frame.label.unique()) != set(LABELS):
            raise ValueError(f"The cleaned {name} split must contain all three sentiment classes.")
    return train, validation, test


def load_airline_benchmark():
    """Load airline tweets only as a clearly labeled cross-domain evaluation set."""
    if not AIRLINE_PATH.exists():
        print("Downloading airline cross-domain benchmark...")
        AIRLINE_PATH.parent.mkdir(parents=True, exist_ok=True)
        try:
            urllib.request.urlretrieve(
                "https://huggingface.co/datasets/osanseviero/twitter-airline-sentiment/resolve/main/Tweets.csv?download=true",
                AIRLINE_PATH,
            )
        except Exception as exc:
            AIRLINE_PATH.unlink(missing_ok=True)
            print(f"Skipping optional airline benchmark: {exc}")
            return None
    try:
        frame = pd.read_csv(AIRLINE_PATH)
    except (OSError, pd.errors.ParserError, UnicodeDecodeError) as exc:
        print(f"Skipping invalid airline benchmark CSV: {exc}")
        return None
    if not {"text", "airline_sentiment"}.issubset(frame.columns):
        return None
    frame = frame[["text", "airline_sentiment"]].dropna()
    frame["text"] = frame["text"].map(clean_text)
    frame["label"] = frame["airline_sentiment"].astype(str).str.lower().str.strip()
    frame = frame[(frame.text.str.len() > 0) & frame.label.isin(LABELS)]
    frame = frame.drop_duplicates(subset=["text", "label"])
    return frame[["text", "label"]] if not frame.empty else None


def main():
    train, validation, test = prepare_splits()
    models = make_models()
    validation_results = {}
    best_name, best_score, best_estimator, best_features = None, -1.0, None, None

    # Use validation only for model selection; do not select a winner on test results.
    for name, estimator in models.items():
        print(f"Training and validating {name}...")
        pipeline = Pipeline([("features", build_vectorizer()), ("classifier", estimator)])
        pipeline.fit(train.text, train.label)
        predicted = pipeline.predict(validation.text)
        metrics = evaluate(validation.label, predicted, LABELS)
        validation_results[name] = metrics
        if metrics["f1_macro"] > best_score:
            best_name, best_score, best_estimator, best_features = name, metrics["f1_macro"], estimator, build_vectorizer

    # Validation experiments found that character fragments complement word phrases.
    # Compare two character widths with the best classical baseline, without using test data.
    for character_range in ((3, 5), (2, 5)):
        name = f"Logistic Regression + word/char {character_range[0]}-{character_range[1]} grams"
        feature_builder = lambda width=character_range: build_word_char_features(width)
        pipeline = Pipeline([("features", feature_builder()),
                             ("classifier", LogisticRegression(max_iter=1800,
                                                                class_weight="balanced"))])
        print(f"Training and validating {name}...")
        pipeline.fit(train.text, train.label)
        predicted = pipeline.predict(validation.text)
        metrics = evaluate(validation.label, predicted, LABELS)
        validation_results[name] = metrics
        if metrics["f1_macro"] > best_score:
            best_name, best_score = name, metrics["f1_macro"]
            best_estimator, best_features = LogisticRegression(max_iter=1800,
                                                               class_weight="balanced"), feature_builder

    # Keep the publisher's test split untouched until model selection is complete.
    final_pipeline = Pipeline([("features", best_features()), ("classifier", best_estimator)])
    fit_data = pd.concat([train, validation], ignore_index=True).drop_duplicates("text")
    final_pipeline.fit(fit_data.text, fit_data.label)
    test_predictions = final_pipeline.predict(test.text)
    test_metrics = evaluate(test.label, test_predictions, LABELS)
    test_metrics_by_source = {}
    if "source" in test.columns:
        for source in sorted(test.source.astype(str).unique()):
            mask = test.source.astype(str).eq(source)
            if set(test.loc[mask, "label"].unique()) == set(LABELS):
                test_metrics_by_source[source] = evaluate(
                    test.loc[mask, "label"], test_predictions[mask.to_numpy()], LABELS
                )

    model_dir = ROOT / "models"
    model_dir.mkdir(exist_ok=True)
    joblib.dump(
        {"model": final_pipeline.named_steps["classifier"],
         "vectorizer": final_pipeline.named_steps["features"], "labels": LABELS,
         "selected_model": best_name, "artifact_version": ARTIFACT_VERSION},
        model_dir / "sentiment_bundle.joblib",
    )
    joblib.dump(final_pipeline.named_steps["classifier"], model_dir / "sentiment_model.joblib")
    joblib.dump(final_pipeline.named_steps["features"], model_dir / "tfidf_vectorizer.joblib")

    airline = load_airline_benchmark()
    airline_metrics = None
    if airline is not None:
        airline_metrics = evaluate(airline.label, final_pipeline.predict(airline.text), LABELS)

    report = {
        "training_dataset": "Sentiment Merged (SST-3 and DynaSent Rounds 1 and 2)",
        "training_dataset_source": "https://huggingface.co/datasets/jbeno/sentiment_merged",
        "license": "MIT (dataset card; source components include Apache-2.0 and CC BY 4.0)",
        "split_sizes": {"train": int(len(train)), "validation": int(len(validation)),
                        "test": int(len(test)), "final_fit": int(len(fit_data))},
        "class_counts": {split: {str(label): int(count) for label, count in frame.label.value_counts().items()}
                         for split, frame in (("train", train), ("validation", validation), ("test", test))},
        "selection_metric": "validation macro F1",
        "validation_model_comparison": validation_results,
        "selected_model": best_name,
        "held_out_test": test_metrics,
        "held_out_test_by_source": test_metrics_by_source,
        "airline_cross_domain_test": airline_metrics,
        "airline_test_rows": int(len(airline)) if airline is not None else 0,
    }
    baseline_path = model_dir / "airline_baseline_evaluation.json"
    if baseline_path.exists():
        with baseline_path.open(encoding="utf-8-sig") as baseline_file:
            baseline = json.load(baseline_file)
        report["previous_airline_model_reference"] = {
            "note": "Earlier 80/20 random split on airline tweets; not directly comparable to the new review-domain test split.",
            "selected_model": baseline.get("selected_model"),
            "metrics": {name: {key: values.get(key) for key in ("accuracy", "f1_macro")}
                        for name, values in baseline.get("models", {}).items()},
        }
    (model_dir / "evaluation.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({
        "selected_model": best_name,
        "split_sizes": report["split_sizes"],
        "validation_macro_f1": {name: metrics["f1_macro"]
                                for name, metrics in validation_results.items()},
        "held_out_test": {key: value for key, value in test_metrics.items()
                          if key not in ("classification_report", "confusion_matrix")},
        "airline_cross_domain_test": (
            {key: value for key, value in airline_metrics.items()
             if key not in ("classification_report", "confusion_matrix")}
            if airline_metrics else "unavailable"
        ),
    }, indent=2))


if __name__ == "__main__":
    main()

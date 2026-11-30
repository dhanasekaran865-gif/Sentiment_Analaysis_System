import joblib
import pytest
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from backend.predict import load_artifacts, predict_text
from backend.predict import ARTIFACT_VERSION


@pytest.fixture
def bundle():
    texts = ["love this wonderful product", "great and excellent", "hate this awful product",
             "terrible and disappointing", "package arrived yesterday", "the item is on the table"]
    labels = ["positive", "positive", "negative", "negative", "neutral", "neutral"]
    vectorizer = TfidfVectorizer()
    x = vectorizer.fit_transform(texts)
    model = LogisticRegression().fit(x, labels)
    return {"model": model, "vectorizer": vectorizer, "labels": sorted(set(labels)),
            "artifact_version": ARTIFACT_VERSION}


def test_prediction_returns_model_output(bundle):
    result = predict_text("wonderful excellent", bundle)
    assert result["sentiment"] == "positive"
    assert 0 <= result["confidence"] <= 1


def test_empty_input_rejected(bundle):
    with pytest.raises(ValueError):
        predict_text("  ", bundle)


def test_unrecognized_words_report_no_prediction(bundle):
    with pytest.raises(ValueError, match="no terms"):
        predict_text("qzxvplm", bundle)


def test_missing_model_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_artifacts(tmp_path / "missing.joblib")


def test_artifact_load_round_trip(tmp_path, bundle):
    path = tmp_path / "bundle.joblib"
    joblib.dump(bundle, path)
    loaded = load_artifacts(path)
    assert predict_text("wonderful excellent", loaded)["sentiment"] == "positive"

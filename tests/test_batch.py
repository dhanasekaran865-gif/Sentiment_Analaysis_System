import pandas as pd
import pytest
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from backend.batch import analyze_frame


def test_csv_read_and_validation(tmp_path):
    path = tmp_path / "reviews.csv"
    pd.DataFrame({"review": ["good", "bad"]}).to_csv(path, index=False)
    frame = pd.read_csv(path)
    assert frame["review"].tolist() == ["good", "bad"]
    with pytest.raises(FileNotFoundError):
        pd.read_csv(tmp_path / "missing.csv")


def test_empty_dataset():
    assert pd.DataFrame(columns=["review"]).empty


def test_csv_predictions_and_invalid_column():
    texts = ["love this", "great product", "hate this", "awful product", "arrived today", "item delivered"]
    labels = ["positive", "positive", "negative", "negative", "neutral", "neutral"]
    vectorizer = TfidfVectorizer().fit(texts)
    model = LogisticRegression().fit(vectorizer.transform(texts), labels)
    bundle = {"vectorizer": vectorizer, "model": model}
    frame = pd.DataFrame({"review": ["love this", "", None]})
    result, predictions = analyze_frame(frame, "review", bundle)
    assert len(predictions) == 1
    assert result.loc[0, "predicted_sentiment"] == "positive"
    assert pd.isna(result.loc[1, "predicted_sentiment"])
    with pytest.raises(ValueError):
        analyze_frame(frame, "missing", bundle)


def test_batch_rejects_empty_text_column():
    with pytest.raises(ValueError):
        analyze_frame(pd.DataFrame({"review": ["", None]}), "review", {})

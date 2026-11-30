"""Load saved artifacts and run model-backed predictions."""
from pathlib import Path
import re
import joblib
from backend.preprocessing import clean_text

MODEL_PATH = Path("models/sentiment_bundle.joblib")
ARTIFACT_VERSION = 2
_SENTENCE_BOUNDARY = re.compile(r"(?<=[.!?])\s+|[\r\n]+")


def load_artifacts(path=MODEL_PATH):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Model artifact not found at {path}. Train it with: python -m backend.train")
    bundle = joblib.load(path)
    for key in ("model", "vectorizer", "labels"):
        if key not in bundle:
            raise ValueError(f"Model artifact is missing '{key}'. Retrain the model.")
    if bundle.get("artifact_version") != ARTIFACT_VERSION:
        raise ValueError("This model was trained with an older text pipeline. Retrain it with: python -m backend.train")
    return bundle


def split_sentences(text):
    """Split a review into simple sentence-sized pieces for the sentence-trained model."""
    cleaned = clean_text(text)
    if not cleaned:
        return []
    return [part.strip() for part in _SENTENCE_BOUNDARY.split(cleaned) if part.strip()]


def predict_texts(texts, bundle=None, sentence_average=True):
    """Return a prediction and selected-class probability for every input text.

    Sentence averaging puts multi-sentence reviews closer to the sentence-length
    examples used in training and allows positive and negative statements to offset.
    Inputs with no recognized features return (None, None).
    """
    bundle = bundle or load_artifacts()
    model = bundle["model"]
    classes = [str(label) for label in model.classes_]
    class_indices = {label: index for index, label in enumerate(classes)}
    pieces, owners = [], []
    for owner, text in enumerate(texts):
        sentences = split_sentences(text) if sentence_average else [clean_text(text)]
        for sentence in sentences:
            if sentence:
                pieces.append(sentence)
                owners.append(owner)
    labels = [None] * len(texts)
    confidences = [None] * len(texts)
    if not pieces:
        return list(zip(labels, confidences))

    features = bundle["vectorizer"].transform(pieces)
    recognized = features.getnnz(axis=1) > 0
    if not recognized.any():
        return list(zip(labels, confidences))
    owners = [owner for owner, keep in zip(owners, recognized) if keep]
    features = features[recognized]

    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(features)
        sums = [[0.0] * len(classes) for _ in texts]
        counts = [0] * len(texts)
        for owner, row in zip(owners, probabilities):
            sums[owner] = [total + float(value) for total, value in zip(sums[owner], row)]
            counts[owner] += 1
        for owner, count in enumerate(counts):
            if count:
                average = [value / count for value in sums[owner]]
                selected = max(range(len(classes)), key=average.__getitem__)
                labels[owner] = classes[selected]
                confidences[owner] = float(average[selected])
    else:
        predictions = model.predict(features)
        votes = [[] for _ in texts]
        for owner, prediction in zip(owners, predictions):
            votes[owner].append(str(prediction))
        for owner, items in enumerate(votes):
            if items:
                counts = {label: items.count(label) for label in set(items)}
                labels[owner] = max(counts, key=counts.get)
    return list(zip(labels, confidences))


def predict_text(text, bundle=None):
    if not clean_text(text):
        raise ValueError("Enter some text to analyze.")
    bundle = bundle or load_artifacts()
    label, confidence = predict_texts([text], bundle)[0]
    if label is None:
        raise ValueError("This text has no terms the model recognizes. Add a little more descriptive context and try again.")
    return {"sentiment": label, "confidence": confidence}

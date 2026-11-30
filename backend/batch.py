"""Validate CSV data and append model predictions to a copy of the dataset."""
import pandas as pd

from backend.predict import predict_texts


def analyze_frame(frame, text_column, bundle):
    if not isinstance(frame, pd.DataFrame) or frame.empty:
        raise ValueError("The uploaded CSV has no rows.")
    if text_column not in frame.columns:
        raise ValueError(f"Text column '{text_column}' was not found.")
    valid = frame[text_column].notna() & frame[text_column].astype(str).str.strip().ne("")
    if not valid.any():
        raise ValueError("The selected column contains no valid text.")
    valid_index = frame.index[valid]
    batch_predictions = predict_texts(frame.loc[valid, text_column].astype(str).tolist(), bundle)
    recognized = [label is not None for label, _ in batch_predictions]
    if not any(recognized):
        raise ValueError("The selected rows contain no terms the model recognizes.")
    predictions = [label for label, _ in batch_predictions if label is not None]
    result = frame.copy()
    result["predicted_sentiment"] = pd.NA
    recognized_index = valid_index[recognized]
    result.loc[recognized_index, "predicted_sentiment"] = predictions
    confidences = [confidence for label, confidence in batch_predictions if label is not None]
    if any(confidence is not None for confidence in confidences):
        result["model_confidence"] = pd.NA
        result.loc[recognized_index, "model_confidence"] = confidences
    return result, pd.Series(predictions)

# AI-Based Sentiment Analysis System

A locally runnable three-class text classifier for positive, negative, and neutral feedback. The application uses a real scikit-learn model trained on labeled text; it does not call an external AI service or return hardcoded sentiment results.

## Requirements

- Python 3.10 or newer
- Internet access on the first training run to download the source CSV

## Install and run

From this project directory:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m backend.train
python -m streamlit run app.py
```

The training command downloads the publisher-provided training, validation, and test CSVs to `data/raw/sentiment_merged/`. It trains three TF-IDF classifiers, chooses the model by validation macro F1, and evaluates that chosen model once on the untouched test set. It also reports a separate cross-domain evaluation on airline tweets. Model artifacts and measured metrics are written to `models/`. The selected model is refit on the train and validation splits for use in the app.

Run the automated tests with:

```powershell
python -m pytest
```

## Features

- Single-text sentiment analysis with the selected trained model and probability estimate.
- CSV batch analysis with a selectable text column, prediction labels, optional confidence scores, preview, and downloadable output.
- Analytics for batch predictions or single-text predictions from the current browser session.
- Per-browser-session prediction history with a clear-history action. It is not persisted to shared storage.
- Input cleaning shared across training and inference. It normalizes casing and whitespace, removes HTML and URLs, and keeps common words and negation because short inputs may rely on them.
- Training evaluation includes accuracy, macro precision, macro recall, macro F1, confusion matrix, and per-class scores. The report is generated at training time in `models/evaluation.json`.

## Dataset and attribution

The primary training data is [Sentiment Merged](https://huggingface.co/datasets/jbeno/sentiment_merged), which combines SST-3 movie-review sentences and DynaSent rounds 1 and 2 into source-provided train, validation, and test sets. Its dataset card describes 102,097 training rows, 5,421 validation rows, and 6,530 test rows, and identifies the combined dataset as MIT licensed while documenting source components under Apache-2.0 and CC BY 4.0. The original [DynaSent repository](https://github.com/cgpotts/dynasent) provides dataset description and attribution details. The project downloads `train_all.csv`, `val_all.csv`, and `test_all.csv` as separate files, then removes duplicate text crossing split boundaries. The latest run retained 101,906 train, 5,407 validation, and 6,518 test examples.

The [Twitter US Airline Sentiment dataset](https://huggingface.co/datasets/osanseviero/twitter-airline-sentiment) remains a separate, optional cross-domain benchmark only; it is not mixed into the general model's training data. It contains 2015 airline tweets and is licensed CC BY-NC-SA 4.0, so check its non-commercial, share-alike terms before redistribution or commercial use.

## Architecture

```text
app.py                     Streamlit interface
backend/preprocessing.py   Shared text cleaning
backend/feature_extraction.py  Word/phrase and character TF-IDF features
backend/train.py           Dataset preparation, validation selection, test evaluation, artifact creation
backend/predict.py         Artifact loading and model-backed inference
backend/evaluation.py      Held-out metric calculation
backend/analytics.py       Prediction distribution summaries
tests/                     Focused preprocessing, inference, and CSV tests
```

## Metrics and model selection

Run `python -m backend.train`; it prints the observed model comparison and writes all metrics to `models/evaluation.json`. The winner is selected by validation macro F1, then evaluated on the untouched publisher test split. Accuracy, macro precision/recall/F1, confusion matrix, and per-class scores are included. The airline result is reported separately to show whether review-domain performance transfers to tweets.

Latest run (2026-11-27): Logistic Regression with word and character TF-IDF features (2–5 character n-grams) won on validation macro F1 (**0.6665**, versus **0.6571** for word-only Logistic Regression). On the held-out review test it scored **67.54% accuracy** and **0.6734 macro F1** (negative F1 0.668, neutral 0.644, positive 0.708). On the separate airline benchmark it scored **68.89% accuracy** and **0.6500 macro F1**. The word-plus-character change improved macro F1 by about **0.84 percentage points** on the held-out review split and **3.34 points** on the airline benchmark compared with word-only TF-IDF. Source-specific held-out review macro F1 was 0.706 for DynaSent Round 1, 0.607 for Round 2, and 0.539 for SST-3, showing substantial source variation. Source-balanced weighting experiments lowered validation macro F1 to 0.657 and 0.628, so the current model keeps the unweighted training mix; those trials are recorded in `models/evaluation.json`. A historical word-only score is retained in `models/word_only_baseline_evaluation.json`. These are modest measured improvements, not evidence that the system is ready for every review domain.

### Full-review external evaluation

The saved model was also evaluated, without further training or threshold tuning, on the official test split of [EduRABSA_SA](https://huggingface.co/datasets/yhua219/EduRABSA_SA), a manually annotated student-review dataset. The test split had 2,500 source rows; one invalid/blank label was excluded, leaving 2,499 reviews. This is an education-review domain, so it is an external transfer check rather than a representative product-review test. The Hugging Face metadata says CC BY-NC-4.0, while the [original repository](https://github.com/yhua219/edurabsa_dataset_and_annotation_tool) states CC BY-NC-SA 4.0; the data is used locally for evaluation only and is not bundled.

On these full-review texts, whole-review inference scored **69.07% accuracy** and **0.5642 macro F1**. Sentence averaging (averaging each sentence's class probabilities) scored **66.51% accuracy** and **0.6051 macro F1** in a diagnostic run; neutral F1 rose from **0.192** to **0.350**, while positive F1 was 0.795 and negative F1 0.670. The sentence averaging rule was selected on a separate 1,000-review validation sample from EduRABSA's training split. Because the official test results were already inspected before that decision, these test figures are diagnostic and not a fresh unbiased final estimate. The test set averaged 40.6 words; just 94 reviews exceeded 100 words, so performance on very long paragraphs remains under-tested. Length buckets and confidence calibration are in `models/edurabsa_full_review_evaluation.json`. Reproduce the check with `python -m backend.evaluate_long_reviews` after installing dependencies. Do not use this test set to tune a new model and then report it as an unbiased final test.

## Limitations

- This remains a classical TF-IDF model: it learns word/two-word phrase patterns and character fragments, not full paragraph meaning or long-range context. The training data is made of review sentences, so paragraph-level performance needs separate evaluation.
- Neutral sentiment remains the weakest class on the independent education full-review test (0.350 F1 with sentence averaging). Accuracy alone hides this because the benchmark contains many positive reviews. Target-domain neutral reviews need more carefully labeled examples and a fresh evaluation set before treating the model as reliable for paragraphs.
- Mixed review paragraphs still tend to receive one of the three labels; the model does not have a dedicated “mixed” category. A tested mixed laptop paragraph was labeled positive at about 59% estimated probability, so its label should be treated as uncertain.
- Short, unfamiliar text may contain no words from the training vocabulary. In that case the app asks for more descriptive context instead of returning a prior-only class guess.
- Sarcasm, mixed opinions, slang, context-dependent meaning, and domain shift remain difficult. More data alone does not guarantee better accuracy; label quality, domain match, class coverage, and a clean test protocol matter.
- Confidence is the model's estimated class probability, not the probability that an individual prediction is correct. Calibration can still be imperfect.
- The app server processes submitted review text. Prediction history is kept only in the active browser session (up to 200 entries) and is not written to shared persistent storage. Avoid submitting sensitive personal information.

## Deploy on Streamlit Community Cloud

The repository can be deployed from [Streamlit Community Cloud](https://share.streamlit.io/): select this repository, branch `main`, and entrypoint `app.py`. In Advanced settings, choose Python 3.12. The requirements file pins the model's scikit-learn and NumPy versions for compatibility with the checked-in model artifact. Community Cloud runs the app on its server; review text is sent to that server for inference but is not written to shared persistent history. Session history clears when the browser session ends or the app restarts.

## License

The application code in this project is offered under the MIT License. The separately downloaded dataset retains its own CC BY-NC-SA 4.0 terms.

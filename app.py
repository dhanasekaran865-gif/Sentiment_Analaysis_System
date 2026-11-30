"""Streamlit user interface for the local sentiment classifier."""
import pandas as pd
import streamlit as st

from backend.analytics import LABELS, summarize
from backend.batch import analyze_frame
from backend.database import add_prediction, clear_history, get_history
from backend.predict import load_artifacts, predict_text

st.set_page_config(page_title="Sentiment Analysis", page_icon="", layout="wide")
st.title("Sentiment Analysis System")
st.caption("Classify customer feedback with a locally trained machine learning model.")
page = st.sidebar.radio("Navigate", ["Home / Overview", "Sentiment Analyzer", "Batch Analysis", "Analytics",
                                      "Prediction History", "About Project"], index=1)


@st.cache_resource(show_spinner="Loading trained model...")
def model_bundle():
    return load_artifacts()


if page == "Home / Overview":
    st.subheader("Overview")
    st.write("Analyze feedback one message at a time or process a CSV file. The application uses a locally trained three-class text model and stores single-text prediction history in SQLite.")
    try:
        bundle = model_bundle()
        st.success(f"Trained model ready: {bundle.get('selected_model', 'model artifact loaded')}")
    except (FileNotFoundError, ValueError, OSError) as exc:
        st.info(f"Train the model to get started: `python -m backend.train` ({exc})")
elif page == "Sentiment Analyzer":
    st.subheader("Analyze a review or comment")
    text = st.text_area("Text", placeholder="Type or paste feedback here...", height=150)
    if st.button("Analyze sentiment", type="primary"):
        if not text.strip():
            st.warning("Enter some text to analyze.")
        else:
            try:
                bundle = model_bundle()
                result = predict_text(text, bundle)
                label = result["sentiment"].capitalize()
                message = f"Predicted sentiment: **{label}**"
                if result["sentiment"] == "positive":
                    st.success(message)
                elif result["sentiment"] == "negative":
                    st.error(message)
                else:
                    st.info(message)
                if result["confidence"] is not None:
                    st.metric("Model confidence", f"{result['confidence']:.1%}")
                    st.caption("Confidence is the model's estimated class probability, not a guarantee of correctness.")
                st.caption("For multi-sentence text, the result averages sentence-level model probabilities.")
                add_prediction(text, result["sentiment"], result["confidence"])
            except (FileNotFoundError, ValueError, OSError) as exc:
                st.error(str(exc))

elif page == "Batch Analysis":
    st.subheader("Analyze a CSV file")
    uploaded = st.file_uploader("Upload CSV", type=["csv"])
    if uploaded:
        try:
            frame = pd.read_csv(uploaded)
            if frame.empty:
                st.error("The uploaded CSV has no rows.")
            elif len(frame.columns) == 0:
                st.error("The uploaded CSV has no columns.")
            else:
                column = st.selectbox("Text column", frame.columns.tolist())
                if st.button("Analyze CSV", type="primary"):
                    bundle = model_bundle()
                    analyzed, predictions = analyze_frame(frame, column, bundle)
                    st.session_state["last_batch_predictions"] = predictions
                    st.dataframe(analyzed.head(100), use_container_width=True)
                    st.download_button("Download analyzed CSV", analyzed.to_csv(index=False).encode("utf-8-sig"),
                                       "sentiment_analysis_results.csv", "text/csv")
        except (UnicodeDecodeError, pd.errors.ParserError, ValueError, OSError) as exc:
            st.error(f"Could not process this CSV: {exc}")

elif page == "Analytics":
    st.subheader("Prediction analytics")
    series = st.session_state.get("last_batch_predictions")
    if series is None:
        history = get_history(limit=None)
        series = pd.Series([row["sentiment"] for row in history], dtype="object")
    summary = summarize(series)
    cols = st.columns(4)
    cols[0].metric("Reviews analyzed", summary["total"])
    for i, label in enumerate(LABELS, start=1):
        cols[i].metric(label.capitalize(), summary["counts"][label])
    chart_data = pd.DataFrame({"Count": summary["counts"],
                               "Percentage": summary["percentages"]})
    st.bar_chart(chart_data["Count"], color="#53705e")
    st.dataframe(chart_data, use_container_width=True)
    st.caption("Analytics reflect predictions from the current batch or saved single-text history.")

elif page == "Prediction History":
    st.subheader("Recent predictions")
    if st.button("Clear prediction history"):
        clear_history()
        st.success("Prediction history cleared.")
    history = get_history()
    if history:
        st.dataframe(pd.DataFrame(history), use_container_width=True, hide_index=True)
    else:
        st.info("No saved predictions yet.")

else:
    st.subheader("About this project")
    st.write("A practical three-class sentiment classifier using text preprocessing, TF-IDF features, and a selected scikit-learn model. Predictions run locally; text is not sent to an external AI service.")
    st.write("Training data: Twitter US Airline Sentiment, collected in February 2015 and labeled positive, negative, or neutral. See the README for attribution and license details.")
    st.write("Train the model with `python -m backend.train` before starting the app.")

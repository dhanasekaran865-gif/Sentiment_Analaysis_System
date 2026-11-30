"""Streamlit user interface for the local sentiment classifier."""
import hashlib
from datetime import datetime, timezone

import pandas as pd
import streamlit as st

from backend.analytics import LABELS, summarize
from backend.batch import analyze_frame
from backend.predict import load_artifacts, predict_text


st.set_page_config(
    page_title="Sentiment Studio",
    page_icon="◈",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    :root {
        --ink: #e8eef8;
        --muted: #97a6ba;
        --panel: #111b2c;
        --panel-soft: #0e1726;
        --line: rgba(153, 177, 204, .15);
        --mint: #70e1bd;
        --mint-dark: #183c39;
    }
    html, body, [class*="css"] {
        font-family: Inter, ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
    }
    [data-testid="stAppViewContainer"] {
        background:
            radial-gradient(ellipse at 82% 0%, rgba(53, 106, 115, .14), transparent 34%),
            #0b1120;
        color: var(--ink);
    }
    [data-testid="stHeader"] { background: transparent; }
    [data-testid="stMainBlockContainer"] {
        max-width: 1120px;
        padding: 2.4rem 2.6rem 4rem;
    }
    [data-testid="stSidebar"] {
        background: #0e1726;
        border-right: 1px solid var(--line);
    }
    [data-testid="stSidebar"] > div:first-child { padding-top: 1.5rem; }
    [data-testid="stVerticalBlockBorderWrapper"] {
        background: linear-gradient(145deg, rgba(18, 29, 47, .92), rgba(14, 23, 38, .96));
        border: 1px solid var(--line);
        border-radius: 18px;
    }
    .brand-lockup { display:flex; align-items:center; gap:.7rem; margin:.35rem 0 2rem; }
    .brand-mark {
        display:grid; place-items:center; width:38px; height:38px; border-radius:12px;
        color:#071a1b; background:linear-gradient(140deg,#83f0cd,#50b8b4); font-size:1.25rem; font-weight:800;
        box-shadow:0 8px 24px rgba(80,184,180,.2);
    }
    .brand-name { color:#eef5fd; font-size:1rem; font-weight:720; letter-spacing:-.02em; }
    .brand-caption { color:#8091a8; font-size:.7rem; letter-spacing:.13em; text-transform:uppercase; margin-top:.1rem; }
    .eyebrow { color:var(--mint); font-size:.72rem; font-weight:750; letter-spacing:.16em; text-transform:uppercase; }
    .hero { padding:.7rem 0 1.6rem; }
    .hero h1 { color:#f2f6fc; font-size:clamp(2.25rem,5vw,3.65rem); line-height:1.06; letter-spacing:-.055em; margin:.75rem 0 .85rem; }
    .hero p { color:#a6b4c6; font-size:1.04rem; line-height:1.65; max-width:680px; margin:0; }
    .page-title { color:#edf3fa; font-size:1.8rem; font-weight:720; letter-spacing:-.04em; margin:.25rem 0 .25rem; }
    .page-subtitle { color:var(--muted); margin:0 0 1.35rem; }
    .hint-row { display:flex; justify-content:space-between; gap:1rem; color:#8292a8; font-size:.78rem; padding:.4rem .1rem .8rem; }
    .sample-label { color:#aab7c8; font-size:.82rem; font-weight:650; margin:0 0 .35rem; }
    .result-card { padding:1.2rem 1.35rem; margin-top:1rem; border:1px solid var(--line); border-radius:16px; background:rgba(17,27,44,.92); }
    .result-top { display:flex; align-items:center; justify-content:space-between; gap:1rem; }
    .result-kicker { color:#9aabc0; font-size:.75rem; letter-spacing:.1em; text-transform:uppercase; }
    .result-label { font-size:1.45rem; font-weight:760; letter-spacing:-.03em; margin-top:.22rem; }
    .result-pill { border-radius:999px; padding:.35rem .7rem; font-size:.75rem; font-weight:700; border:1px solid currentColor; }
    .positive { color:#70e1bd; }
    .negative { color:#ff8f99; }
    .neutral { color:#8fc6ff; }
    .confidence-track { height:7px; border-radius:99px; background:#243247; overflow:hidden; margin:1rem 0 .55rem; }
    .confidence-fill { height:100%; border-radius:99px; background:linear-gradient(90deg,#4bb7a5,#a2edcf); }
    .confidence-caption { color:#8c9db2; font-size:.78rem; }
    .privacy-note { color:#8192a8; font-size:.82rem; line-height:1.5; }
    .overview-stat { height:100%; min-height:106px; padding:1.1rem 1.2rem; border:1px solid var(--line); border-radius:15px; background:rgba(17,27,44,.75); }
    .overview-stat strong { display:block; color:#edf5fd; font-size:1.25rem; letter-spacing:-.025em; margin-bottom:.3rem; }
    .overview-stat span { color:#94a5ba; font-size:.82rem; line-height:1.45; }
    [data-testid="stTextArea"] textarea {
        background:#0b1422; border:1px solid #26364c; border-radius:12px; color:#e8eef8;
        line-height:1.6; padding:1rem; min-height:160px;
    }
    [data-testid="stTextArea"] textarea:focus { border-color:#54c5b2; box-shadow:0 0 0 2px rgba(84,197,178,.16); }
    [data-testid="stTextInput"] input, [data-testid="stSelectbox"] div[data-baseweb="select"] > div {
        background:#0b1422; border-color:#26364c; border-radius:10px;
    }
    .stButton > button, [data-testid="stDownloadButton"] button {
        border-radius:10px; border:1px solid #31445b; background:#172438; color:#dce7f3;
        font-weight:650; transition:all .16s ease;
    }
    .stButton > button:hover, [data-testid="stDownloadButton"] button:hover {
        border-color:#67cfb6; color:#a4f2d9; background:#192d3b;
    }
    .stButton > button[kind="primary"], [data-testid="stBaseButton-primary"] {
        color:#071817; background:linear-gradient(100deg,#78e5c0,#51c5b3); border:0;
        box-shadow:0 8px 22px rgba(73,190,165,.18); font-weight:760;
    }
    .stButton > button[kind="primary"]:hover, [data-testid="stBaseButton-primary"]:hover {
        color:#071817; border:0; filter:brightness(1.06); box-shadow:0 10px 28px rgba(73,190,165,.26);
    }
    [data-testid="stMetric"] { background:rgba(17,27,44,.75); border:1px solid var(--line); padding:1rem 1.1rem; border-radius:14px; }
    [data-testid="stMetricLabel"] { color:#9aaabe; }
    [data-testid="stMetricValue"] { color:#eff6ff; }
    [data-testid="stDataFrame"] { border:1px solid var(--line); border-radius:12px; overflow:hidden; }
    hr { border-color:var(--line); }
    @media (max-width: 760px) {
        [data-testid="stMainBlockContainer"] { padding:1.5rem 1rem 3rem; }
        .hero h1 { font-size:2.35rem; }
        .hero { padding-top:.4rem; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


PAGES = [
    "Home / Overview",
    "Sentiment Analyzer",
    "Batch Analysis",
    "Analytics",
    "Prediction History",
    "About Project",
]


def page_heading(title, subtitle):
    st.markdown(
        f'<div class="eyebrow">Sentiment Studio</div><div class="page-title">{title}</div>'
        f'<p class="page-subtitle">{subtitle}</p>',
        unsafe_allow_html=True,
    )


def load_sample(value):
    st.session_state["analyzer_input"] = value


def get_session_history():
    return st.session_state.setdefault("prediction_history", [])


def add_session_prediction(input_text, sentiment, confidence):
    history = get_session_history()
    history.insert(0, {
        "input_text": str(input_text),
        "sentiment": str(sentiment),
        "confidence": confidence,
        "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
    })
    del history[200:]


def render_result(result):
    label = result["sentiment"].lower()
    color = label if label in {"positive", "negative", "neutral"} else "neutral"
    confidence = result["confidence"]
    percent = f"{confidence:.1%}" if confidence is not None else "Unavailable"
    fill = max(0, min(100, confidence * 100)) if confidence is not None else 0
    st.markdown(
        f"""
        <div class="result-card">
          <div class="result-top">
            <div><div class="result-kicker">Model prediction</div>
              <div class="result-label {color}">{label.capitalize()}</div></div>
            <span class="result-pill {color}">{label.capitalize()}</span>
          </div>
          <div class="confidence-track"><div class="confidence-fill" style="width:{fill:.1f}%"></div></div>
          <div class="confidence-caption">Estimated class probability: <strong>{percent}</strong>
            · A model estimate, not a guarantee of correctness.</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


@st.cache_resource(show_spinner="Loading trained model...")
def model_bundle():
    return load_artifacts()


st.sidebar.markdown(
    '<div class="brand-lockup"><div class="brand-mark">◈</div><div>'
    '<div class="brand-name">Sentiment Studio</div>'
    '<div class="brand-caption">Feedback intelligence</div></div></div>',
    unsafe_allow_html=True,
)
page = st.sidebar.radio("Navigate", PAGES, index=1, label_visibility="collapsed")
st.sidebar.markdown("---")
st.sidebar.markdown('<div class="privacy-note">◉ &nbsp; No external AI API · session-only history</div>', unsafe_allow_html=True)


if page == "Home / Overview":
    st.markdown(
        '<div class="hero"><div class="eyebrow">A clearer read on customer feedback</div>'
        '<h1>Listen beyond the words.</h1>'
        '<p>Explore the tone in a review, comment, or CSV using a locally trained three-class model.</p></div>',
        unsafe_allow_html=True,
    )
    try:
        bundle = model_bundle()
        st.success(f"Model ready · {bundle.get('selected_model', 'Local sentiment model')}")
    except (FileNotFoundError, ValueError, OSError) as exc:
        st.info(f"Train the model to get started: `python -m backend.train` ({exc})")
    overview_cols = st.columns(3)
    overview_cards = [
        ("Three sentiment classes", "Positive, neutral, and negative feedback."),
        ("Two ways to analyze", "Single reviews or a CSV batch."),
        ("Private by session", "History stays in your session; the app uses no external AI API."),
    ]
    for col, (title, description) in zip(overview_cols, overview_cards):
        with col:
            st.markdown(
                f'<div class="overview-stat"><strong>{title}</strong><span>{description}</span></div>',
                unsafe_allow_html=True,
            )
    page_heading("Pick up where you need", "Analyze a single review, process a file, or explore recent results.")
    cols = st.columns(3)
    with cols[0], st.container(border=True):
        st.markdown("### ✦ &nbsp; Analyze text")
        st.write("Paste a review or comment and get a sentiment estimate with model confidence.")
    with cols[1], st.container(border=True):
        st.markdown("### ▤ &nbsp; Batch a CSV")
        st.write("Choose a text column, review the predictions, and download the annotated file.")
    with cols[2], st.container(border=True):
        st.markdown("### ◷ &nbsp; See activity")
        st.write("Review your session's predictions and summaries of batch results.")

elif page == "Sentiment Analyzer":
    st.markdown(
        '<div class="hero"><div class="eyebrow">Three-class text analysis</div>'
        '<h1>What does this review feel like?</h1>'
        '<p>Paste customer feedback below. For longer reviews, the model averages predictions across sentences.</p></div>',
        unsafe_allow_html=True,
    )
    if "analyzer_input" not in st.session_state:
        st.session_state["analyzer_input"] = ""
    if "last_analysis" not in st.session_state:
        st.session_state["last_analysis"] = None

    with st.container(border=True):
        st.markdown('<div class="sample-label">Start with a sample, or paste your own</div>', unsafe_allow_html=True)
        sample_cols = st.columns(3)
        samples = {
            "Positive example": "The staff were welcoming, the room was spotless, and everything worked perfectly. I had a great stay and would happily come back.",
            "Neutral example": "The package arrived on the date shown. Both items matched their descriptions and worked as expected during the week.",
            "Negative example": "The order arrived late, the item was damaged, and customer support never replied. I would not buy from this store again.",
        }
        for col, (name, sample) in zip(sample_cols, samples.items()):
            with col:
                st.button(name, key=f"sample_{name}", on_click=load_sample, args=(sample,), use_container_width=True)

        with st.form("analyzer_form", border=False):
            feedback = st.text_area(
                "Review or comment",
                key="analyzer_input",
                placeholder="Paste customer feedback here…",
                height=190,
                label_visibility="visible",
            )
            word_count = len(feedback.split())
            st.markdown(
                f'<div class="hint-row"><span>Tip: include the full review for a more representative result.</span>'
                f'<span>{word_count:,} words</span></div>',
                unsafe_allow_html=True,
            )
            submitted = st.form_submit_button("Analyze sentiment  →", type="primary", use_container_width=True)

    if submitted:
        if not feedback.strip():
            st.warning("Add a review or comment before analyzing it.")
        else:
            try:
                result = predict_text(feedback, model_bundle())
                st.session_state["last_analysis"] = {"text": feedback, **result}
                add_session_prediction(feedback, result["sentiment"], result["confidence"])
            except (FileNotFoundError, ValueError, OSError) as exc:
                st.error(str(exc))

    latest = st.session_state.get("last_analysis")
    if latest and latest["text"] == feedback and latest.get("sentiment"):
        render_result(latest)

elif page == "Batch Analysis":
    page_heading("Batch analysis", "Classify a CSV of reviews in one pass and keep the enriched file for your workflow.")
    with st.container(border=True):
        uploaded = st.file_uploader(
            "Upload a CSV file",
            type=["csv"],
            help="The app server processes the file. Uploaded contents are not saved to shared history.",
        )
        if uploaded:
            try:
                frame = pd.read_csv(uploaded)
                if frame.empty or len(frame.columns) == 0:
                    st.error("This CSV does not contain any rows to analyze.")
                else:
                    st.markdown(f"**{uploaded.name}** &nbsp; · &nbsp; {len(frame):,} rows", unsafe_allow_html=True)
                    column = st.selectbox("Column with review text", frame.columns.tolist())
                    if st.button("Analyze CSV  →", type="primary"):
                        analyzed, predictions = analyze_frame(frame, column, model_bundle())
                        st.session_state["last_batch_predictions"] = predictions
                        st.session_state["last_batch_result"] = analyzed
                        st.session_state["last_batch_identity"] = hashlib.sha256(uploaded.getvalue()).hexdigest()
            except (UnicodeDecodeError, pd.errors.ParserError, ValueError, OSError) as exc:
                st.error(f"Could not process this CSV: {exc}")

    if (uploaded and st.session_state.get("last_batch_identity") == hashlib.sha256(uploaded.getvalue()).hexdigest()
            and st.session_state.get("last_batch_result") is not None):
        analyzed = st.session_state["last_batch_result"]
        predictions = st.session_state["last_batch_predictions"]
        summary = summarize(predictions)
        a, b, c = st.columns(3)
        a.metric("Rows classified", f"{summary['total']:,}")
        b.metric("Positive", f"{summary['counts']['positive']:,}")
        c.metric("Negative / Neutral", f"{summary['counts']['negative'] + summary['counts']['neutral']:,}")
        st.dataframe(analyzed.head(100), use_container_width=True, hide_index=True)
        st.download_button(
            "Download analyzed CSV",
            analyzed.to_csv(index=False).encode("utf-8-sig"),
            "sentiment_analysis_results.csv",
            "text/csv",
            type="primary",
        )
        st.caption("Showing up to 100 rows in the preview. The download contains the complete result.")

elif page == "Analytics":
    page_heading("Prediction analytics", "A quick view of how saved or batch predictions are distributed.")
    series = st.session_state.get("last_batch_predictions")
    source_label = "Most recent batch"
    if series is None:
        history = get_session_history()
        series = pd.Series([row["sentiment"] for row in history], dtype="object")
        source_label = "This browser session"
    summary = summarize(series)
    st.caption(f"Source · {source_label}")
    cols = st.columns(4)
    cols[0].metric("Reviews analyzed", f"{summary['total']:,}")
    for i, label in enumerate(LABELS, start=1):
        cols[i].metric(label.capitalize(), f"{summary['counts'][label]:,}")
    chart_data = pd.DataFrame({"Count": summary["counts"], "Percentage": summary["percentages"]})
    with st.container(border=True):
        st.markdown("#### Sentiment distribution")
        st.bar_chart(chart_data["Count"], color="#70e1bd")
        st.dataframe(chart_data, use_container_width=True)
    st.caption("Analytics describe model predictions; they are not a measure of model accuracy.")

elif page == "Prediction History":
    page_heading("Your session history", "Predictions are visible only in this browser session and clear when it ends.")
    history = get_session_history()
    if history:
        st.caption(f"{len(history):,} recent predictions · maximum 200")
        st.dataframe(pd.DataFrame(history), use_container_width=True, hide_index=True)
        with st.expander("Clear this session's history"):
            st.warning("This removes the predictions kept in this browser session.")
            if st.button("Clear session history", type="secondary"):
                st.session_state["prediction_history"] = []
                st.success("Session history cleared.")
                st.rerun()
    else:
        with st.container(border=True):
            st.markdown("### Nothing here yet")
            st.write("Predictions you make in the Sentiment Analyzer will appear here.")

else:
    page_heading("About the project", "A three-class sentiment classifier for exploring customer feedback.")
    about_cols = st.columns(3)
    about_cards = [
        ("Three classes", "Positive · Neutral · Negative"),
        ("Model", "TF-IDF + scikit-learn"),
        ("Inference", "On this device"),
    ]
    for col, (title, description) in zip(about_cols, about_cards):
        with col:
            st.markdown(
                f'<div class="overview-stat"><strong>{title}</strong><span>{description}</span></div>',
                unsafe_allow_html=True,
            )
    with st.container(border=True):
        st.markdown("#### What it does")
        st.write(
            "The system uses text preprocessing, word and character TF-IDF features, and a selected "
            "scikit-learn classifier. It can analyze one review or process a CSV. Multi-sentence inputs "
            "use an average of sentence-level probabilities."
        )
        st.markdown("#### What to keep in mind")
        st.write(
            "The model returns one of three labels and has no dedicated mixed-sentiment class. "
            "Its confidence is an estimate rather than a guarantee, and accuracy depends on how closely "
            "new feedback matches the labeled training examples."
        )
    st.markdown(
        '<div class="privacy-note">The app server processes submitted text. The classifier does not call an external AI API. '
        'Prediction history stays in your active session and is not written to shared storage.</div>',
        unsafe_allow_html=True,
    )

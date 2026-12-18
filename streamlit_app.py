"""Streamlit demo for the AI Text Detector.

Same trained pipeline as the FastAPI backend (backend/model.pkl), packaged as a
single-file app so the detector can be tried in the browser without running
anything locally.

Run it with:
    streamlit run streamlit_app.py
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import streamlit as st


ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "backend" / "model.pkl"
METRICS_PATH = ROOT / "backend" / "metrics.json"

SAMPLES = {
    "Human-written": (
        "i think that schools should start later in the morning because students are always "
        "tired and cant focus in the first class. when i wake up at 6 am to go to school i feel "
        "sleepy all day and i dont understand anything the teacher says. if school started at 9 "
        "we would all be more awake and our grades would be better. also teachers would be less "
        "stressed because they wouldnt have to rush in the morning either."
    ),
    "AI-generated": (
        "In today's rapidly evolving educational landscape, the question of school start times "
        "has emerged as a pivotal consideration for administrators and policymakers alike. "
        "Research consistently demonstrates that adolescent circadian rhythms are biologically "
        "shifted toward later sleep onset, a finding that underscores the importance of aligning "
        "institutional schedules with developmental science. Consequently, delaying the start of "
        "the school day represents a transformative, evidence-based intervention that fosters "
        "improved academic outcomes, enhanced student well-being, and a more holistic approach "
        "to learning."
    ),
}


@st.cache_resource(show_spinner="Loading the classifier...")
def load_model():
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_metrics() -> dict:
    if METRICS_PATH.exists():
        return json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    return {}


def classify(text: str) -> tuple[str, float]:
    model = load_model()
    label = int(model.predict([text])[0])
    probability = float(model.predict_proba([text])[0][1])
    return ("AI-generated" if label == 1 else "Human-written"), probability


st.set_page_config(page_title="AI Text Detector", page_icon=":material/search:", layout="wide")

st.markdown(
    """
    <style>
      .block-container { padding-top: 2.2rem; max-width: 1100px; }
      .verdict {
        border-radius: 14px;
        padding: 18px 22px;
        text-align: center;
        font-weight: 800;
        font-size: 1.35rem;
        margin-bottom: 6px;
      }
      .verdict.ai { background: #fff1f2; border: 1.5px solid rgba(220,53,69,.18); color: #dc3545; }
      .verdict.human { background: #ecfdf5; border: 1.5px solid rgba(13,158,110,.18); color: #0d9e6e; }
      .big-pct { text-align: center; font-size: 3.6rem; font-weight: 800; line-height: 1.1; }
      .caption { text-align: center; color: #64748b; font-size: .78rem; font-weight: 700;
                 letter-spacing: .08em; text-transform: uppercase; }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("AI Text Detector")
st.caption(
    "TF-IDF + Logistic Regression trained on the AI vs Human text dataset. "
    "Paste a paragraph and see whether the model thinks it was written by a person or a model."
)

if not MODEL_PATH.exists():
    st.error(
        "backend/model.pkl is missing. Train the model first (notebooks/model_training.ipynb "
        "or training/train_model.py) and reload this page."
    )
    st.stop()

metrics = load_metrics()

left, right = st.columns([1.15, 0.85], gap="large")

with left:
    if "text" not in st.session_state:
        st.session_state.text = ""

    st.write("**Input text**")
    sample_cols = st.columns(len(SAMPLES))
    for column, (name, sample) in zip(sample_cols, SAMPLES.items()):
        if column.button(f"Use {name.lower()} sample", use_container_width=True):
            st.session_state.text = sample

    text = st.text_area(
        "Text to analyze",
        key="text",
        height=320,
        placeholder="Paste any essay, paragraph, or article here...",
        label_visibility="collapsed",
    )
    st.caption(f"{len(text)} characters")

    analyze = st.button("Analyze Text", type="primary", use_container_width=True)

with right:
    st.write("**Result**")
    if analyze:
        if len(text.strip()) < 10:
            st.warning("Enter at least 10 characters of text.")
        else:
            with st.spinner("Scoring..."):
                label, ai_probability = classify(text)
            css = "ai" if label == "AI-generated" else "human"
            st.markdown(
                f'<div class="verdict {css}">{label}</div>'
                f'<div class="big-pct">{ai_probability * 100:.1f}%</div>'
                f'<div class="caption">chance of being AI-generated</div>',
                unsafe_allow_html=True,
            )
    else:
        st.info("Pick a sample or paste your own text, then press Analyze Text.")

if metrics:
    with st.expander("Model card and test-set metrics"):
        accuracy = metrics.get("test_accuracy")
        f1 = metrics.get("best_cv_f1")
        cols = st.columns(3)
        if accuracy is not None:
            cols[0].metric("Test accuracy", f"{accuracy * 100:.2f}%")
        if f1 is not None:
            cols[1].metric("Best CV F1", f"{f1:.4f}")
        params = metrics.get("best_params", {})
        if params:
            cols[2].metric("Vocabulary", f"{params.get('tfidf__max_features', 0):,} features")
        st.json(metrics, expanded=False)
        st.caption(
            "Held-out test set: 97,447 rows from the AI vs Human text dataset "
            "(Kaggle: shanegerami/ai-vs-human-text). The model was trained on essay-length "
            "text, so very short snippets are less reliable than full paragraphs."
        )

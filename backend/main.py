from __future__ import annotations

import json
import os
import threading
from pathlib import Path
from typing import Optional

import joblib
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field


BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parent
FRONTEND_DIR = PROJECT_ROOT / "frontend"
MODEL_PATH = Path(os.environ.get("MODEL_PATH", str(BASE_DIR / "model.pkl")))
METRICS_PATH = BASE_DIR / "metrics.json"

# Guardrail so a single request cannot push an enormous document through the model.
MAX_CHARS = 20_000

app = FastAPI(
    title="AI Generated Text Detector API",
    description=(
        "Classifies a piece of text as AI-generated or human-written using a "
        "TF-IDF + Logistic Regression pipeline trained on the AI vs Human text dataset."
    ),
    version="1.1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

class PredictionRequest(BaseModel):
    text: str = Field(..., min_length=1, description="Text to classify")


class PredictionResponse(BaseModel):
    prediction: str
    confidence: float
    ai_probability: float


_model = None
_model_error: Optional[str] = None
_model_lock = threading.Lock()


def get_model():
    """Load the pipeline once and keep it in memory."""
    global _model, _model_error
    if _model is not None:
        return _model

    with _model_lock:
        if _model is not None:
            return _model
        if not MODEL_PATH.exists():
            _model_error = (
                f"Model file not found at {MODEL_PATH}. "
                "Train it with training/train_model.py or run the notebook, "
                "or point MODEL_PATH at a trained model.pkl."
            )
            return None
        try:
            _model = joblib.load(MODEL_PATH)
            _model_error = None
        except Exception as exc:  # pragma: no cover - surfaced through /health
            _model_error = f"Could not load the model: {exc}"
            return None

    return _model


@app.get("/health")
def health():
    model = get_model()
    payload = {"status": "ok", "model_loaded": model is not None}
    if model is None:
        payload["detail"] = _model_error
    return payload


@app.get("/metrics")
def metrics():
    if not METRICS_PATH.exists():
        raise HTTPException(status_code=404, detail="Metrics file not found")
    return json.loads(METRICS_PATH.read_text(encoding="utf-8"))


@app.post("/predict", response_model=PredictionResponse)
def predict(payload: PredictionRequest):
    text = payload.text.strip()
    if not text:
        raise HTTPException(status_code=400, detail="Text cannot be empty")
    if len(text) > MAX_CHARS:
        raise HTTPException(
            status_code=413,
            detail=f"Text is too long ({len(text)} characters). The limit is {MAX_CHARS}.",
        )

    model = get_model()
    if model is None:
        raise HTTPException(status_code=503, detail=_model_error or "Model is not loaded")

    try:
        predicted_class = int(model.predict([text])[0])
        if hasattr(model, "predict_proba"):
            ai_probability = float(model.predict_proba([text])[0][1])
        else:
            ai_probability = 1.0 if predicted_class == 1 else 0.0
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    confidence = ai_probability if predicted_class == 1 else 1.0 - ai_probability
    label = "AI-generated" if predicted_class == 1 else "Human-written"

    return PredictionResponse(
        prediction=label,
        confidence=round(confidence, 4),
        ai_probability=round(ai_probability, 4),
    )


# The static UI is mounted after every API route so those routes always win.
# Mounting it at "/" keeps the relative asset paths in index.html working
# (style.css, script.js), so the app is usable straight from the server root.
if FRONTEND_DIR.exists():
    app.mount("/frontend", StaticFiles(directory=FRONTEND_DIR, html=True), name="frontend")
    app.mount("/", StaticFiles(directory=FRONTEND_DIR, html=True), name="ui")

from pathlib import Path
import json

import joblib
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field


BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parent
FRONTEND_DIR = PROJECT_ROOT / "frontend"
MODEL_PATH = BASE_DIR / "model.pkl"
METRICS_PATH = BASE_DIR / "metrics.json"

app = FastAPI(title="AI Generated Text Detector API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

if FRONTEND_DIR.exists():
    app.mount("/frontend", StaticFiles(directory=FRONTEND_DIR, html=True), name="frontend")


class PredictionRequest(BaseModel):
    text: str = Field(..., min_length=1, description="Text to classify")


class PredictionResponse(BaseModel):
    prediction: str
    confidence: float


def load_model():
    if not MODEL_PATH.exists():
        raise RuntimeError(
            "Model file not found. Run notebooks/model_training.ipynb first "
            "to create backend/model.pkl."
        )
    return joblib.load(MODEL_PATH)


model = None


@app.on_event("startup")
def startup_event():
    global model
    model = load_model()


@app.get("/")
def root():
    return {"message": "AI Generated Text Detector API is running"}


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/metrics")
def metrics():
    if not METRICS_PATH.exists():
        raise HTTPException(status_code=404, detail="Metrics file not found")

    return json.loads(METRICS_PATH.read_text(encoding="utf-8"))


@app.post("/predict", response_model=PredictionResponse)
def predict(payload: PredictionRequest):
    if model is None:
        raise HTTPException(status_code=503, detail="Model is not loaded")

    text = payload.text.strip()
    if not text:
        raise HTTPException(status_code=400, detail="Text cannot be empty")

    try:
        predicted_class = int(model.predict([text])[0])

        if hasattr(model, "predict_proba"):
            probabilities = model.predict_proba([text])[0]
            confidence = float(max(probabilities))
        else:
            confidence = 0.0
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    label = "AI-generated" if predicted_class == 1 else "Human-written"

    return PredictionResponse(
        prediction=label,
        confidence=round(confidence, 4),
    )

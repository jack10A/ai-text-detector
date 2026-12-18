# AI Text Detector

Classifies a piece of text as **human-written** or **AI-generated** with a TF-IDF + Logistic Regression
pipeline, and serves it through a FastAPI backend and a small web UI.

**Live demo: <https://ai-text-detector-nlp.streamlit.app/>** (no install needed)

Trained on the [AI vs Human text dataset](https://www.kaggle.com/datasets/shanegerami/ai-vs-human-text):
**99.89% test accuracy** on a held-out set of 97,447 texts.

| Human-written input | AI-generated input |
| --- | --- |
| ![Human sample](docs/demo-human.png) | ![AI sample](docs/demo-ai.png) |

## What is in the repo

```text
backend/
  main.py            FastAPI app: /predict, /health, /metrics, and the UI at /
  model.pkl          Trained scikit-learn pipeline (TF-IDF + Logistic Regression)
  metrics.json       Test-set accuracy, confusion matrix, classification report
frontend/
  index.html         Single-page UI (textarea, sample buttons, verdict card)
  style.css
  script.js
streamlit_app.py     Same model packaged as a Streamlit app (hosted demo)
training/
  train_model.py     Command-line training script (grid search + evaluation)
notebooks/
  model_training.ipynb   Notebook version of the training run
run_app.py           One-command local start (API + UI)
requirements.txt     Pinned dependencies
```

## Quick start

Python 3.10+ is required. The trained model is already committed, so no training step is needed.

```bash
pip install -r requirements.txt
python run_app.py
```

`run_app.py` starts the API and the UI together and opens <http://127.0.0.1:8001>.
Press a sample button (or paste your own text) and click **Analyze Text**.

To serve it on another host or port:

```bash
APP_HOST=0.0.0.0 PORT=8080 python run_app.py
```

## Run the API and UI separately

```bash
cd backend
uvicorn main:app --reload --port 8001
```

Then open <http://127.0.0.1:8001> for the UI and <http://127.0.0.1:8001/docs> for the
interactive API docs.

| Method | Path | Description |
| --- | --- | --- |
| `GET` | `/` | The web UI |
| `GET` | `/health` | Service status and whether the model loaded |
| `GET` | `/metrics` | Test-set metrics of the committed model |
| `POST` | `/predict` | Classify one piece of text |

### `POST /predict`

```bash
curl -X POST http://127.0.0.1:8001/predict \
  -H "Content-Type: application/json" \
  -d '{"text": "In today'\''s rapidly evolving landscape, organizations must leverage..."}'
```

```json
{
  "prediction": "AI-generated",
  "confidence": 0.9528,
  "ai_probability": 0.9528
}
```

- `prediction` is `AI-generated` or `Human-written`
- `confidence` is the model's probability for the label it returned
- `ai_probability` is always the probability of the AI-generated class, which is what the UI shows
- Empty text returns `400`, and text over 20,000 characters returns `413`

## Hosted demo

The deployed version runs `streamlit_app.py` on Streamlit Community Cloud:
<https://ai-text-detector-nlp.streamlit.app/>

To run that same app locally:

```bash
streamlit run streamlit_app.py
```

## The model

The committed `backend/model.pkl` is a scikit-learn `Pipeline`:

1. `TfidfVectorizer` — word 1-2 grams, `min_df=2`, `max_df=0.85`, 100,000 features, sublinear TF
2. `LogisticRegression` — `C=2.0`, `class_weight="balanced"`, `liblinear` solver

Selected by 3-fold grid search on F1 and evaluated on a 20% stratified held-out split:

| Metric | Value |
| --- | --- |
| Test accuracy | 99.89% |
| Best CV F1 | 0.9977 |
| Human-written precision / recall | 0.9988 / 0.9994 |
| AI-generated precision / recall | 0.9990 / 0.9980 |
| Confusion matrix | `[[61124, 36], [73, 36214]]` |

`scikit-learn==1.6.1` is pinned in `requirements.txt` because that is the version the committed
model was trained with.

### Retraining

```bash
python training/train_model.py                     # full grid search on data/AI_Human.csv
python training/train_model.py --sample-size 50000 # faster run on a sample
```

The dataset is not committed (it is large). Download it from
[Kaggle](https://www.kaggle.com/datasets/shanegerami/ai-vs-human-text) and place it at
`data/AI_Human.csv` with `text` and `generated` columns (`0` = human, `1` = AI).
The script writes `backend/model.pkl` and `backend/metrics.json`.

## Limitations

- The training data is essay-length text, so the model is much less reliable on very short
  snippets (a single sentence or a tweet). Give it a full paragraph for a meaningful score.
- A high score is evidence, not proof. Stylistic detectors are sensitive to editing, translation
  and to text that was rewritten by a person after generation.
- The UI's confidence is the classifier's own probability and is not calibrated against a
  labelled set of unseen texts.

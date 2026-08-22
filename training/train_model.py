from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline


def find_dataset(project_root: Path, explicit_path: str | None) -> Path:
    if explicit_path:
        path = Path(explicit_path)
        if path.exists():
            return path
        raise FileNotFoundError(f"Dataset not found: {path}")

    local_path = project_root / "data" / "AI_Human.csv"
    if local_path.exists():
        return local_path

    kaggle_root = Path("/kaggle/input")
    if kaggle_root.exists():
        csv_files = sorted(kaggle_root.rglob("*.csv"))
        if csv_files:
            return csv_files[0]

    raise FileNotFoundError(
        "Dataset not found. Put the CSV at data/AI_Human.csv or pass --data-path."
    )


def load_and_prepare_data(data_path: Path) -> tuple[pd.Series, pd.Series]:
    df = pd.read_csv(data_path)

    required_columns = {"text", "generated"}
    missing_columns = required_columns - set(df.columns)
    if missing_columns:
        raise ValueError(f"Missing required columns: {sorted(missing_columns)}")

    df = df[["text", "generated"]].dropna()
    df["text"] = df["text"].astype(str).str.strip()
    df = df[df["text"] != ""]
    df["generated"] = df["generated"].astype(int)

    return df["text"], df["generated"]


def train_model(x_train: pd.Series, y_train: pd.Series) -> GridSearchCV:
    pipeline = Pipeline(
        steps=[
            (
                "tfidf",
                TfidfVectorizer(
                    stop_words="english",
                    strip_accents="unicode",
                    sublinear_tf=True,
                ),
            ),
            (
                "model",
                LogisticRegression(
                    max_iter=2000,
                    class_weight="balanced",
                    solver="liblinear",
                    random_state=42,
                ),
            ),
        ]
    )

    param_grid = {
        "tfidf__max_features": [50000, 100000],
        "tfidf__ngram_range": [(1, 1), (1, 2)],
        "tfidf__min_df": [2, 3],
        "tfidf__max_df": [0.85, 0.95],
        "model__C": [0.5, 1.0, 2.0],
    }

    search = GridSearchCV(
        estimator=pipeline,
        param_grid=param_grid,
        scoring="f1",
        cv=3,
        n_jobs=-1,
        verbose=2,
    )
    search.fit(x_train, y_train)
    return search


def evaluate(model: Pipeline, x_test: pd.Series, y_test: pd.Series) -> dict:
    y_pred = model.predict(x_test)
    report = classification_report(
        y_test,
        y_pred,
        target_names=["Human-written", "AI-generated"],
        output_dict=True,
    )

    return {
        "accuracy": accuracy_score(y_test, y_pred),
        "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
        "classification_report": report,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-path", default=None)
    parser.add_argument("--output-dir", default="backend")
    parser.add_argument("--sample-size", type=int, default=None)
    args = parser.parse_args()

    project_root = Path.cwd()
    data_path = find_dataset(project_root, args.data_path)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading dataset: {data_path}")
    x, y = load_and_prepare_data(data_path)

    if args.sample_size:
        sample_size = min(args.sample_size, len(x))
        if sample_size < len(x):
            full_data = pd.concat([x, y], axis=1)
            sampled, _ = train_test_split(
                full_data,
                train_size=sample_size,
                random_state=42,
                stratify=y,
            )
            x = sampled["text"]
            y = sampled["generated"]
            print(f"Using stratified sample: {sample_size} rows")

    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    print(f"Training rows: {len(x_train)}")
    print(f"Test rows: {len(x_test)}")
    print("Training with GridSearchCV...")
    search = train_model(x_train, y_train)

    best_model = search.best_estimator_
    metrics = evaluate(best_model, x_test, y_test)
    metrics["best_params"] = search.best_params_
    metrics["best_cv_f1"] = search.best_score_

    model_path = output_dir / "model.pkl"
    metrics_path = output_dir / "metrics.json"

    joblib.dump(best_model, model_path)
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    print(f"Best CV F1: {search.best_score_:.4f}")
    print(f"Test accuracy: {metrics['accuracy']:.4f}")
    print(f"Saved model: {model_path}")
    print(f"Saved metrics: {metrics_path}")


if __name__ == "__main__":
    main()

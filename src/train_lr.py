"""Task 3 - Logistic Regression spam classifier."""

from __future__ import annotations

import json

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression

from src.features import ARTIFACTS_DIR
from src.preprocess import PROJECT_ROOT
from src.train_nb import evaluate, load_features

MODEL_PATH = ARTIFACTS_DIR / "logistic_regression.joblib"
METRICS_PATH = ARTIFACTS_DIR / "metrics_lr.json"


def build_model() -> LogisticRegression:
    # Settings picked by 5-fold cross-validation on the TRAINING set only
    # (mean F1: C=1 -> 0.957, C=10 -> 0.965, C=100 -> 0.968; C=10 chosen as
    # nearly as good with less overfitting risk).
    # Spam is ~16% of the data; "balanced" weights it up so the model
    # doesn't favor predicting ham (without it, C=1 F1 drops to 0.846).
    # liblinear suits small sparse binary problems.
    return LogisticRegression(
        C=10.0,
        class_weight="balanced",
        solver="liblinear",
        max_iter=1000,
        random_state=42,
    )


def run() -> None:
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    X_train, X_test, y_train, y_test = load_features()

    model = build_model()
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    metrics = evaluate(y_test, y_pred)
    joblib.dump(model, MODEL_PATH)
    METRICS_PATH.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")

    print("Logistic Regression test metrics (pos_label=spam/1)")
    print(f"  accuracy : {metrics['accuracy']:.4f}")
    print(f"  precision: {metrics['precision']:.4f}")
    print(f"  recall   : {metrics['recall']:.4f}")
    print(f"  f1       : {metrics['f1']:.4f}")
    print(f"  confusion_matrix:\n{np.array(metrics['confusion_matrix'])}")
    print(f"Wrote {MODEL_PATH.relative_to(PROJECT_ROOT)}")
    print(f"Wrote {METRICS_PATH.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    run()

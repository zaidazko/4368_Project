"""Helper functions used by the spam detection app."""

from pathlib import Path

import joblib
import numpy as np

from src.preprocess import clean_text


# These files come from the models trained by the group.
MODEL_FILES = {
    "Naive Bayes": "naive_bayes.joblib",
    "SVM": "svm.joblib",
    "Logistic Regression": "logistic_regression.joblib",
}


def available_models(artifacts_dir: Path) -> dict[str, Path]:
    """Only list models that have been saved to the project folder."""
    return {
        name: artifacts_dir / filename
        for name, filename in MODEL_FILES.items()
        if (artifacts_dir / filename).is_file()
    }


def load_files(model_path: str, vectorizer_path: str):
    """Load the selected trained model and shared TF-IDF vectorizer."""
    model = joblib.load(model_path)
    vectorizer = joblib.load(vectorizer_path)
    return model, vectorizer


def _spam_class_index(model) -> int:
    """Return the output-column index corresponding to spam label 1."""
    classes = np.asarray(getattr(model, "classes_", [0, 1]))
    matches = np.where(classes == 1)[0]
    if matches.size == 0:
        raise ValueError("The selected model does not contain spam label 1.")
    return int(matches[0])


def analyze_email(email_text: str, model, vectorizer) -> dict[str, int | float | None]:
    """Predict an email and return any confidence signal the model supports.

    ``spam_probability`` is populated only for models that implement
    ``predict_proba`` (Naive Bayes and Logistic Regression in this project).
    Linear SVM does not produce calibrated probabilities, so for that model we
    expose its signed decision margin instead.
    """
    cleaned_text = clean_text(email_text)
    if not cleaned_text:
        raise ValueError("Please enter an email containing some words or numbers.")

    features = vectorizer.transform([cleaned_text])
    prediction = int(model.predict(features)[0])

    spam_probability = None
    decision_score = None

    if hasattr(model, "predict_proba"):
        probabilities = np.asarray(model.predict_proba(features))[0]
        spam_probability = float(probabilities[_spam_class_index(model)])
    elif hasattr(model, "decision_function"):
        raw_score = float(np.asarray(model.decision_function(features)).reshape(-1)[0])
        classes = np.asarray(getattr(model, "classes_", [0, 1]))
        # For binary classifiers, a positive score favors classes_[1].
        if classes.size == 2 and classes[1] != 1:
            raw_score *= -1.0
        decision_score = raw_score

    return {
        "prediction": prediction,
        "spam_probability": spam_probability,
        "decision_score": decision_score,
    }


def classify_email(email_text: str, model, vectorizer) -> int:
    """Backward-compatible helper returning only 1 (spam) or 0 (not spam)."""
    return int(analyze_email(email_text, model, vectorizer)["prediction"])

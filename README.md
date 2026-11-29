# COSC 4368 — Spam Email Classifier

Team: Ali Shaikh, Zaid Azkoul, Yousif Husni, Rakib Khalil

Spam vs ham classification using TF-IDF features and classical ML models (Naive Bayes, SVM, Logistic Regression).

## Setup

```bash
pip install -r requirements.txt
```

## Task 1 pipeline (dataset → TF-IDF → Naive Bayes)

Run from the project root in order:

```bash
python3 -m src.preprocess
python3 -m src.features
python3 -m src.train_nb
```

## Shared artifacts

- `artifacts/tfidf_vectorizer.joblib` — fitted TF-IDF vectorizer
- `artifacts/X_train.npz` / `X_test.npz` — shared TF-IDF features
- `artifacts/y_train.npy` / `y_test.npy` — labels
- `artifacts/naive_bayes.joblib` — Task 1 model
- `artifacts/svm.joblib` — Task 2 model when merged
- `artifacts/logistic_regression.joblib` — Task 3 model when merged

Labels: **0 = not spam (ham)** and **1 = spam**.

## Task 4 — Streamlit app (Yousif)

Yousif's Task 4 is the interactive demo. The app lets a user paste an email, select any available trained model, and receive a **Spam** or **Not Spam** prediction.

### Run it

```bash
pip install -r requirements.txt
streamlit run app.py
```

The app automatically detects model files that exist in `artifacts/`. If a model is missing, it is simply omitted from the selector.

When all three teammate model artifacts are present, the app prefers **Logistic Regression** by default because it currently has the team's strongest test F1 score.

### Prediction flow

1. The user's email is cleaned with the same `clean_text` function used by the training pipeline.
2. The saved team TF-IDF vectorizer transforms the cleaned email.
3. The selected classifier predicts label 0 or 1.
4. The app displays the prediction plus the confidence signal supported by that model.

### Confidence display

- **Logistic Regression / Naive Bayes:** the app displays the model-estimated spam probability from `predict_proba`.
- **Linear SVM:** the app displays the signed decision margin instead of incorrectly presenting it as a probability. Positive values lean toward spam and negative values lean toward not spam.

### Presentation-aligned demo examples

The app includes the same three hand-written examples used on the presentation slide:

- “You have won a FREE vacation. Click here to claim your prize now!”
- “Can we move tomorrow's project meeting to 3pm?”
- “Limited time offer: cheap meds, no prescription needed”

This keeps the live demonstration consistent with the reported slide results.

### Important integration note

Yousif's branch contains the app/inference code. The SVM and Logistic Regression model files are produced on their teammates' branches and must be merged or copied into `artifacts/` before those models appear in the app.

The app is a class demonstration, not a production email-security tool. Predictions and confidence values can be wrong.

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
python3 -m src.preprocess   # clean data + stratified train/test split
python3 -m src.features     # fit TF-IDF on train only; save matrices
python3 -m src.train_nb     # train MultinomialNB; save model + metrics
```

### What gets written

| Path | Description |
|------|-------------|
| `data/raw/spam_or_not_spam.csv` | Original dataset |
| `data/processed/cleaned.csv` | Cleaned labeled emails |
| `data/processed/train.csv` / `test.csv` | Stratified 80/20 split (`random_state=42`) |
| `artifacts/tfidf_vectorizer.joblib` | Fitted `TfidfVectorizer` |
| `artifacts/X_train.npz` / `X_test.npz` | Sparse TF-IDF feature matrices |
| `artifacts/y_train.npy` / `y_test.npy` | Labels (`0`=ham, `1`=spam) |
| `artifacts/naive_bayes.joblib` | Trained Multinomial Naive Bayes |
| `artifacts/metrics_nb.json` | Test accuracy, precision, recall, F1, confusion matrix |

Labels: **`0` = not spam (ham)**, **`1` = spam**. Metrics for Naive Bayes use spam as the positive class.

## For teammates (Tasks 2–4)

### Task 2 (SVM) / Task 3 (Logistic Regression)

Reuse the **same** TF-IDF features and split — do not refit the vectorizer on the full dataset:

```python
import joblib
import numpy as np
from scipy import sparse
from sklearn.svm import LinearSVC  # or LogisticRegression

X_train = sparse.load_npz("artifacts/X_train.npz")
X_test = sparse.load_npz("artifacts/X_test.npz")
y_train = np.load("artifacts/y_train.npy")
y_test = np.load("artifacts/y_test.npy")

# Train your model on X_train, y_train; evaluate on X_test, y_test
# Save your model under artifacts/ (e.g. svm.joblib, logistic_regression.joblib)
```

### Task 4 (app / inference)

Load the best model plus the shared vectorizer. New email text must go through the same cleaning used in training (`src.preprocess.clean_text`), then the vectorizer:

```python
import joblib
from src.preprocess import clean_text

vectorizer = joblib.load("artifacts/tfidf_vectorizer.joblib")
model = joblib.load("artifacts/naive_bayes.joblib")  # or best model from Task 2/3

text = clean_text("paste email body here")
X = vectorizer.transform([text])
pred = model.predict(X)[0]  # 0 = ham, 1 = spam
```

## Project layout

```
data/raw/           # original CSV
data/processed/     # cleaned + train/test CSVs
artifacts/          # vectorizer, feature matrices, models, metrics
src/preprocess.py   # cleaning + split
src/features.py     # TF-IDF
src/train_nb.py     # Naive Bayes (Task 1)
src/train_svm.py    # Linear SVM (Task 2)
src/train_lr.py     # Logistic Regression (Task 3)
src/evaluate.py     # 3-model comparison table + charts (Task 3)
```

## Task 3 — Logistic Regression & evaluation (Rakib)

Run from the project root after Tasks 1 and 2:

```bash
python -m src.train_lr    # train Logistic Regression; save model + metrics
python -m src.evaluate    # compare all three models; write table + charts
```

| Path | Description |
|------|-------------|
| `artifacts/logistic_regression.joblib` | Trained Logistic Regression |
| `artifacts/metrics_lr.json` | LR test metrics (same format as NB/SVM) |
| `artifacts/model_comparison.csv` | Side-by-side metrics for all three models |
| `artifacts/charts/metric_comparison.png` | Accuracy / precision / recall / F1 bar chart |
| `artifacts/charts/confusion_matrices.png` | Confusion matrix for each model |

**Model settings.** `C=10`, `class_weight="balanced"`, `solver="liblinear"`, chosen by
5-fold cross-validation on the training set only (the test set was not used for tuning).
Balanced class weights mattered most: spam is only ~16% of the data, and without them
cross-validated F1 at `C=1` was 0.846 vs 0.957 with them.

### Results (test set, 600 emails, spam = positive class)

| Model | Accuracy | Precision | Recall | F1 | Ham flagged as spam | Spam missed |
|---|---|---|---|---|---|---|
| Naive Bayes | 0.970 | 1.000 | 0.818 | 0.900 | 0 | 18 |
| SVM | 0.993 | 0.990 | 0.970 | 0.980 | 1 | 3 |
| **Logistic Regression** | **0.995** | 0.990 | **0.980** | **0.985** | 1 | 2 |

![Metric comparison](artifacts/charts/metric_comparison.png)

![Confusion matrices](artifacts/charts/confusion_matrices.png)

**Takeaways.**
- **Logistic Regression is the best model** (highest accuracy, recall, and F1), with SVM a
  very close second: the gap is a single spam email on this test set.
- **Naive Bayes never flagged a real email as spam** (precision 1.0) but **missed 18 of 99
  spam emails**, so its recall and F1 are clearly the lowest.
- Accuracy alone hides this: NB still scores 97% accuracy because most emails are ham,
  which is why recall and F1 are the better metrics to compare spam filters on.

## Task 4 — Streamlit app (Yousif)

The app lets you paste email text and predicts **Spam** or **Not Spam**.
It uses the same text cleaning, TF-IDF vectorizer, and saved model files as the training code.

### Run it

From the project folder:

```bash
pip install -r requirements.txt
streamlit run app.py
```

Streamlit should open the app in your browser. Select one of the available models,
enter an email (or choose a sample), and click **Analyze Email**.

The app automatically detects these models if their files are in `artifacts/`:

- `naive_bayes.joblib` (Task 1)
- `svm.joblib` (Task 2; merge the SVM branch first)
- `logistic_regression.joblib` (Task 3)

The existing `artifacts/tfidf_vectorizer.joblib` is also required.
If any model is missing, it simply will not appear in the menu.
The app is a class demo, not a production email-security tool.

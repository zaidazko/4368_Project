"""Streamlit demo for the COSC 4368 spam email classifier project."""

from pathlib import Path

import streamlit as st

from src.inference import analyze_email, available_models, load_files


PROJECT_DIR = Path(__file__).resolve().parent
ARTIFACTS_DIR = PROJECT_DIR / "artifacts"

# These examples match the hand-written emails shown in the presentation.
EXAMPLES = {
    "Write my own": "",
    "Free vacation (spam)": (
        "You have won a FREE vacation. Click here to claim your prize now!"
    ),
    "Project meeting (not spam)": (
        "Can we move tomorrow's project meeting to 3pm?"
    ),
    "Cheap meds offer (spam)": (
        "Limited time offer: cheap meds, no prescription needed"
    ),
}


@st.cache_resource
def load_selected_model(model_path: str, vectorizer_path: str):
    """Cache the selected model and vectorizer after the first load."""
    return load_files(model_path, vectorizer_path)


def default_model_index(model_names: list[str]) -> int:
    """Prefer the team's strongest model while still handling missing files."""
    for preferred in ("Logistic Regression", "SVM", "Naive Bayes"):
        if preferred in model_names:
            return model_names.index(preferred)
    return 0


st.set_page_config(page_title="Spam Email Classifier", page_icon="📧")
st.title("📧 Spam Email Classifier")
st.write(
    "Paste an email below to see whether one of our machine-learning models "
    "classifies it as spam."
)

models = available_models(ARTIFACTS_DIR)
vectorizer_path = ARTIFACTS_DIR / "tfidf_vectorizer.joblib"

if not vectorizer_path.is_file():
    st.error("The TF-IDF vectorizer is missing from the artifacts folder.")
    st.stop()

if not models:
    st.error("No trained models were found in the artifacts folder.")
    st.stop()

model_names = list(models)
selected_model = st.selectbox(
    "Choose a model",
    model_names,
    index=default_model_index(model_names),
)

example = st.selectbox("Try an example (optional)", list(EXAMPLES))
email_text = st.text_area(
    "Email text",
    value=EXAMPLES[example],
    key=f"email_{example}",
    height=190,
    placeholder="Paste the email message here...",
)

if st.button("Analyze Email", type="primary"):
    if not email_text.strip():
        st.warning("Please enter an email first.")
    else:
        try:
            model, vectorizer = load_selected_model(
                str(models[selected_model]), str(vectorizer_path)
            )
            result = analyze_email(email_text, model, vectorizer)
            prediction = result["prediction"]

            if prediction == 1:
                st.warning("Prediction: SPAM 🚫")
            elif prediction == 0:
                st.success("Prediction: NOT SPAM ✅")
            else:
                st.error("The model returned an unexpected result.")

            if result["spam_probability"] is not None:
                spam_probability = float(result["spam_probability"])
                st.metric(
                    "Model-estimated spam probability",
                    f"{spam_probability * 100:.1f}%",
                )
                st.progress(int(round(spam_probability * 100)))
                st.caption(
                    "This is the selected model's estimate, not a guarantee that "
                    "the email is safe or unsafe."
                )
            elif result["decision_score"] is not None:
                decision_score = float(result["decision_score"])
                st.metric("SVM decision margin", f"{decision_score:+.3f}")
                st.caption(
                    "Positive values lean toward spam and negative values lean "
                    "toward not spam. Linear SVM does not output a calibrated "
                    "probability."
                )
        except (OSError, ValueError, ImportError, EOFError, AttributeError) as error:
            st.error(f"Could not analyze the email: {error}")

with st.expander("How does the app work?"):
    st.write(
        "We clean the email text, transform it with the same TF-IDF vectorizer "
        "used during training, and send those features to the selected model. "
        "Logistic Regression and Naive Bayes can also return a model-estimated "
        "spam probability. The Linear SVM instead returns a signed decision margin."
    )

st.caption(
    "Class project demo only. Predictions can be wrong, so do not rely on this "
    "app alone to decide whether an email is safe."
)

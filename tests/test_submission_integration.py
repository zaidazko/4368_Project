"""Submission-level checks for the combined spam-classifier project."""

import unittest
from pathlib import Path

from src.inference import analyze_email, available_models, load_files


PROJECT_ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = PROJECT_ROOT / "artifacts"
VECTORIZER = ARTIFACTS / "tfidf_vectorizer.joblib"

EXAMPLES = {
    "free_vacation": "You have won a FREE vacation. Click here to claim your prize now!",
    "project_meeting": "Can we move tomorrow's project meeting to 3pm?",
    "cheap_meds": "Limited time offer: cheap meds, no prescription needed",
}

# These are the same hand-written demo outcomes reported in the presentation.
EXPECTED = {
    "Naive Bayes": {
        "free_vacation": 0,
        "project_meeting": 0,
        "cheap_meds": 1,
    },
    "SVM": {
        "free_vacation": 1,
        "project_meeting": 0,
        "cheap_meds": 0,
    },
    "Logistic Regression": {
        "free_vacation": 1,
        "project_meeting": 0,
        "cheap_meds": 1,
    },
}


class SubmissionIntegrationTests(unittest.TestCase):
    def test_all_three_models_are_present(self):
        self.assertTrue(VECTORIZER.is_file())
        self.assertEqual(
            set(available_models(ARTIFACTS)),
            {"Naive Bayes", "SVM", "Logistic Regression"},
        )

    def test_presentation_examples_match_saved_models(self):
        models = available_models(ARTIFACTS)
        for model_name, model_path in models.items():
            with self.subTest(model=model_name):
                model, vectorizer = load_files(str(model_path), str(VECTORIZER))
                for example_name, text in EXAMPLES.items():
                    with self.subTest(example=example_name):
                        result = analyze_email(text, model, vectorizer)
                        self.assertEqual(
                            result["prediction"],
                            EXPECTED[model_name][example_name],
                        )

    def test_confidence_output_matches_model_capabilities(self):
        models = available_models(ARTIFACTS)
        for model_name, model_path in models.items():
            model, vectorizer = load_files(str(model_path), str(VECTORIZER))
            result = analyze_email(EXAMPLES["free_vacation"], model, vectorizer)

            if model_name == "SVM":
                self.assertIsNone(result["spam_probability"])
                self.assertIsNotNone(result["decision_score"])
            else:
                self.assertIsNotNone(result["spam_probability"])
                self.assertIsNone(result["decision_score"])
                self.assertGreaterEqual(result["spam_probability"], 0.0)
                self.assertLessEqual(result["spam_probability"], 1.0)


if __name__ == "__main__":
    unittest.main()

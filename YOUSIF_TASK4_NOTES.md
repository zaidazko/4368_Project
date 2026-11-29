# Yousif — Task 4 Demo & Presentation Notes

## What I built
- Streamlit web interface for the spam classifier.
- Shared inference logic that uses the exact same cleaning and TF-IDF vectorizer as training.
- Automatic detection of whichever trained team models are present.
- Logistic Regression is preferred by default when present because it currently has the best team test F1.
- Probability display for Logistic Regression and Naive Bayes.
- Honest signed decision-margin display for Linear SVM instead of calling the margin a probability.
- Demo examples aligned with the presentation.

## 30–45 second speaking script
“My part of the project was turning the trained classifiers into something a user can actually interact with. I built the Streamlit app, where you can paste in an email, choose one of our available models, and click Analyze Email. The app applies the same cleaning and TF-IDF transformation used during training, then passes those features into the selected classifier. It returns Spam or Not Spam. For Logistic Regression and Naive Bayes, I also display the model’s estimated spam probability. For our Linear SVM, I show its decision margin instead, because that model does not naturally output a calibrated probability. The main point of the app is to show how the models we evaluated can be used on new email text rather than only reporting test-set numbers.”

## If doing a live demo
1. Start with Logistic Regression if its model file is available.
2. Use “Project meeting” first — expected Not Spam.
3. Use “Free vacation” — expected Spam.
4. If time permits, switch models to show that different classifiers can disagree.
5. Do not claim a probability for SVM; call its number the decision margin.

## Likely Q&A
**Q: Why Streamlit?**
A: It let us make a simple interactive interface around the Python model pipeline without building a separate frontend/backend stack.

**Q: Does the app retrain the model?**
A: No. It loads the already-trained model and TF-IDF vectorizer, then performs inference on new text.

**Q: How do you prevent the app from preprocessing an email differently than training?**
A: The app imports and uses the same `clean_text` preprocessing function and the same saved TF-IDF vectorizer from the training pipeline.

**Q: Why is Logistic Regression the default?**
A: In our current test results it had the highest F1 score, about 0.985, narrowly ahead of SVM at about 0.980.

**Q: What does the confidence percentage mean?**
A: For models with `predict_proba`, it is the model-estimated probability for the spam class. It is not a guarantee and we still warn users that predictions can be wrong.

**Q: Why doesn't SVM show a percentage?**
A: We used LinearSVC. It provides a decision function, not a calibrated probability. Showing that margin is more accurate than pretending it is a percentage.

**Q: Can this safely replace a real email security system?**
A: No. It is a class demonstration trained on a limited dataset. A production system would need broader data, stronger validation, monitoring, and security controls.

**Q: What was the hardest integration issue?**
A: Keeping inference consistent with training and making sure the correct vectorizer/model artifacts were loaded. Model-version compatibility also matters for saved scikit-learn files.

## Final Yousif checklist
- [x] Streamlit UI implemented.
- [x] Shared inference helper implemented.
- [x] Same preprocessing/vectorizer path used for inference.
- [x] App handles missing model artifacts gracefully.
- [x] Presentation demo examples added.
- [x] Confidence/probability display added where mathematically supported.
- [x] SVM margin labeled correctly.
- [ ] Teammates' final SVM and Logistic Regression artifacts merged into the integration branch/main.
- [ ] Run one final live demo after those artifacts are merged.

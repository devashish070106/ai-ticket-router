"""
router.py
---------
The actual "AI ticket router". Loads the two trained models (category,
priority) and exposes a single `TicketRouter.route()` call that a real
support-desk system would use: give it a subject + body, get back the
predicted queue, the predicted priority, confidence scores, and a short
human-readable explanation of WHY the model decided that (its top
contributing words) -- this is the "explainable" part of the system.

Both saved models (LinearSVC via CalibratedClassifierCV, and
LogisticRegression) are linear models over TF-IDF features, which is
exactly what makes this explanation possible: a prediction is just a
weighted sum of word weights, so we can list the words that pushed the
decision the hardest.
"""

import json
from pathlib import Path
from typing import Dict, List

import joblib
import numpy as np

from preprocess import build_ticket_text

ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT / "models"


class TicketRouter:
    """Loads the trained category + priority models once, then routes tickets."""

    def __init__(self, models_dir: Path = MODELS_DIR):
        self.category_model = joblib.load(models_dir / "category_model.joblib")
        self.category_vectorizer = joblib.load(
            models_dir / "category_vectorizer.joblib"
        )
        self.priority_model = joblib.load(models_dir / "priority_model.joblib")
        self.priority_vectorizer = joblib.load(
            models_dir / "priority_vectorizer.joblib"
        )
        self.sentiment_model = joblib.load(models_dir / "sentiment_model.joblib")
        self.sentiment_vectorizer = joblib.load(
            models_dir / "sentiment_vectorizer.joblib"
        )

        with open(models_dir / "category_metadata.json") as f:
            self.category_meta = json.load(f)
        with open(models_dir / "priority_metadata.json") as f:
            self.priority_meta = json.load(f)
        with open(models_dir / "sentiment_metadata.json") as f:
            self.sentiment_meta = json.load(f)

    # ----------------------------------------------------------------
    # Explainability helper
    # ----------------------------------------------------------------
    @staticmethod
    def _top_words(vectorizer, model, x_row, predicted_class, top_k=6) -> List[str]:
        """Return the top_k words in this ticket that most pushed the model
        toward `predicted_class`.

        Works for linear models exposed via `.coef_` (LogisticRegression) or
        wrapped inside CalibratedClassifierCV around a LinearSVC (accessed
        via `.calibrated_classifiers_[i].estimator.coef_`). For each word
        present in the ticket, its contribution is
            tfidf_weight_of_word * model_coefficient_for_that_word_and_class
        and we return the highest-contributing words.
        """
        classes = list(model.classes_)
        class_idx = classes.index(predicted_class)

        # Extract a coefficient vector for the predicted class regardless of
        # whether the underlying estimator is calibrated or plain.
        if hasattr(model, "coef_"):
            coef = model.coef_[class_idx] if model.coef_.shape[0] > 1 else model.coef_[0]
        elif hasattr(model, "calibrated_classifiers_"):
            base = model.calibrated_classifiers_[0].estimator
            coef = base.coef_[class_idx] if base.coef_.shape[0] > 1 else base.coef_[0]
        else:
            return []

        feature_names = np.array(vectorizer.get_feature_names_out())
        row = x_row.toarray().ravel()
        nonzero_idx = row.nonzero()[0]

        # contribution of each word actually present in this ticket
        contributions = row[nonzero_idx] * coef[nonzero_idx]
        ranked = sorted(zip(nonzero_idx, contributions), key=lambda t: t[1], reverse=True)
        top = [feature_names[idx] for idx, contrib in ranked[:top_k] if contrib > 0]
        return top

    # ----------------------------------------------------------------
    # Public API
    # ----------------------------------------------------------------
    def route(self, subject: str, body: str, top_k_words: int = 6) -> Dict:
        text = build_ticket_text(subject, body)

        # ---- Category ----
        x_cat = self.category_vectorizer.transform([text])
        cat_pred = self.category_model.predict(x_cat)[0]
        cat_proba = self.category_model.predict_proba(x_cat)[0]
        cat_classes = self.category_model.classes_
        cat_confidence = float(cat_proba[list(cat_classes).index(cat_pred)])
        cat_words = self._top_words(
            self.category_vectorizer, self.category_model, x_cat, cat_pred, top_k_words
        )
        # Top-2 suggestions: helpful when the top category's confidence is
        # low (categories can genuinely overlap, e.g. general "Technical"
        # issues vs. "Customer Service"). Surfacing both lets a human pick
        # in one click instead of the system silently guessing wrong.
        top2_order = np.argsort(cat_proba)[::-1][:2]
        cat_top2 = [
            {"label": cat_classes[i], "confidence": round(float(cat_proba[i]), 3)}
            for i in top2_order
        ]

        # ---- Priority ----
        x_pri = self.priority_vectorizer.transform([text])
        pri_pred = self.priority_model.predict(x_pri)[0]
        pri_proba = self.priority_model.predict_proba(x_pri)[0]
        pri_classes = self.priority_model.classes_
        pri_confidence = float(pri_proba[list(pri_classes).index(pri_pred)])
        pri_words = self._top_words(
            self.priority_vectorizer, self.priority_model, x_pri, pri_pred, top_k_words
        )

        # ---- Sentiment ----
        x_sent = self.sentiment_vectorizer.transform([text])
        sent_pred = self.sentiment_model.predict(x_sent)[0]
        sent_proba = self.sentiment_model.predict_proba(x_sent)[0]
        sent_classes = self.sentiment_model.classes_
        sent_confidence = float(sent_proba[list(sent_classes).index(sent_pred)])
        sent_words = self._top_words(
            self.sentiment_vectorizer, self.sentiment_model, x_sent, sent_pred, top_k_words
        )

        return {
            "category": {
                "prediction": cat_pred,
                "confidence": round(cat_confidence, 3),
                "top_2_suggestions": cat_top2,
                "top_words": cat_words,
                "all_scores": {
                    cls: round(float(p), 3) for cls, p in zip(cat_classes, cat_proba)
                },
            },
            "priority": {
                "prediction": pri_pred,
                "confidence": round(pri_confidence, 3),
                "top_words": pri_words,
                "all_scores": {
                    cls: round(float(p), 3) for cls, p in zip(pri_classes, pri_proba)
                },
            },
            "sentiment": {
                "prediction": sent_pred,
                "confidence": round(sent_confidence, 3),
                "top_words": sent_words,
                "all_scores": {
                    cls: round(float(p), 3) for cls, p in zip(sent_classes, sent_proba)
                },
            },
        }


if __name__ == "__main__":
    router = TicketRouter()

    example_subject = "Server down, urgent!"
    example_body = (
        "Our production server has been completely unreachable for the last "
        "30 minutes. All customers are affected and we are losing revenue "
        "every minute this stays down. Please escalate immediately."
    )

    result = router.route(example_subject, example_body)
    print(json.dumps(result, indent=2))
    print(
        "\nNote: 'sentiment' is derived from a VADER lexicon-based pseudo-label "
        "(no human-labeled sentiment exists in the source dataset) -- treat it "
        "as a rough tone signal, not a certified judgment."
    )

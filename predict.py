"""
Prediction Module for PHISHGUARD.

Loads the persisted Scikit-learn model and feature extraction pipeline via Joblib
and classifies email text locally without logging sensitive email content or
executing/opening any URLs.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Tuple

import joblib

from data_preprocessing import clean_email_text
from feature_extraction import analyze_email_indicators

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"

MODEL_PATH = MODELS_DIR / "phishing_model.pkl"
PIPELINE_PATH = MODELS_DIR / "feature_pipeline.pkl"
METRICS_PATH = MODELS_DIR / "model_metrics.json"


def load_artifacts(
    model_path: Path = MODEL_PATH,
    pipeline_path: Path = PIPELINE_PATH,
) -> Tuple[Any, Any]:
    """Load the saved classifier and feature pipeline from disk."""
    if not model_path.exists() or not pipeline_path.exists():
        raise FileNotFoundError(
            "Trained model artifacts not found. Run 'python train_model.py' first."
        )
    model = joblib.load(model_path)
    pipeline = joblib.load(pipeline_path)
    return model, pipeline


def load_model_metrics(metrics_path: Path = METRICS_PATH) -> Dict[str, Any]:
    """Load saved evaluation metrics JSON if available."""
    if not metrics_path.exists():
        return {}
    return json.loads(metrics_path.read_text(encoding="utf-8"))


def predict_email(
    email_text: Any,
    model: Any = None,
    pipeline: Any = None,
) -> Dict[str, Any]:
    """
    Predict whether an email is Phishing or Safe (Legitimate).

    Raises:
        ValueError: If input is None, not a string, or empty after stripping whitespace.
    """
    if email_text is None or not isinstance(email_text, str):
        raise ValueError("Invalid email input: expected a non-empty text string.")

    cleaned = clean_email_text(email_text)
    if not cleaned:
        raise ValueError("Email input is empty. Please paste or enter email content.")

    if model is None or pipeline is None:
        model, pipeline = load_artifacts()

    features = pipeline.transform([cleaned])
    pred_label = int(model.predict(features)[0])

    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(features)[0]
        confidence_pct = float(probs[pred_label] * 100.0)
        phishing_prob_pct = float(probs[1] * 100.0)
    else:
        confidence_pct = 100.0
        phishing_prob_pct = 100.0 if pred_label == 1 else 0.0

    indicators = analyze_email_indicators(cleaned)
    prediction_text = (
        "PHISHING EMAIL DETECTED"
        if pred_label == 1
        else "SAFE / LEGITIMATE EMAIL"
    )

    return {
        "prediction": prediction_text,
        "label": pred_label,
        "confidence": round(confidence_pct, 2),
        "phishing_probability": round(phishing_prob_pct, 2),
        "indicators": indicators,
    }


if __name__ == "__main__":
    sample = (
        "URGENT: Your bank account is suspended. "
        "Verify your credentials at http://bit.ly/verify-now within 24 hours."
    )
    result = predict_email(sample)
    print(f"Prediction: {result['prediction']}")
    print(f"Model Confidence: {result['confidence']:.2f}%")
    print(f"Suspicious Keywords: {result['indicators']['suspicious_keywords']}")
    print(f"URLs Detected: {result['indicators']['urls']}")

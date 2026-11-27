"""
Automated Tests for PHISHGUARD (Preprocessing, Feature Extraction, and Prediction).

Tests cover:
1. Legitimate email example
2. Suspicious phishing email example
3. Email containing suspicious/shortened URLs
4. Empty email input handling
5. Ordinary text email
6. Preprocessing & feature extraction unit checks
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data_preprocessing import clean_email_text, normalize_label
from feature_extraction import (
    analyze_email_indicators,
    detect_suspicious_keywords,
    detect_urgency_words,
    extract_urls,
    has_shortened_url,
)
from predict import MODEL_PATH, PIPELINE_PATH, predict_email


class TestPreprocessingAndFeatures(unittest.TestCase):
    """Tests for data preprocessing and feature extraction functions."""

    def test_clean_email_text(self) -> None:
        raw = "  Hello   team,\n\nPlease   review   this.  "
        self.assertEqual(clean_email_text(raw), "Hello team, Please review this.")
        self.assertEqual(clean_email_text(None), "")

    def test_normalize_label(self) -> None:
        self.assertEqual(normalize_label("Phishing Email"), 1)
        self.assertEqual(normalize_label("phishing"), 1)
        self.assertEqual(normalize_label(1), 1)
        self.assertEqual(normalize_label("Safe Email"), 0)
        self.assertEqual(normalize_label("legitimate"), 0)
        self.assertEqual(normalize_label(0), 0)
        with self.assertRaises(ValueError):
            normalize_label("unknown_category")

    def test_url_and_shortener_detection(self) -> None:
        text = "Verify at http://bit.ly/3xVerify and https://example.com/help"
        urls = extract_urls(text)
        self.assertEqual(len(urls), 2)
        self.assertTrue(has_shortened_url(urls))

        normal_urls = extract_urls("Visit https://docs.python.org/3/ for docs.")
        self.assertEqual(len(normal_urls), 1)
        self.assertFalse(has_shortened_url(normal_urls))

    def test_keyword_and_urgency_detection(self) -> None:
        text = "URGENT: Your bank password will expire. Verify your account immediately!"
        keywords = detect_suspicious_keywords(text)
        urgency = detect_urgency_words(text)
        self.assertIn("bank", keywords)
        self.assertIn("password", keywords)
        self.assertIn("urgent", urgency)
        self.assertIn("immediately", urgency)

    def test_analyze_email_indicators_structure(self) -> None:
        indicators = analyze_email_indicators("Simple meeting reminder at 10 AM.")
        self.assertIn("text_length", indicators)
        self.assertIn("urls", indicators)
        self.assertIn("suspicious_keywords", indicators)
        self.assertIn("warnings", indicators)


class TestModelPredictions(unittest.TestCase):
    """Tests for saved model predictions across required email scenarios."""

    @classmethod
    def setUpClass(cls) -> None:
        if not MODEL_PATH.exists() or not PIPELINE_PATH.exists():
            raise unittest.SkipTest(
                "Trained model artifacts not found. Run 'python train_model.py' first."
            )

    def test_1_legitimate_email(self) -> None:
        email = (
            "Hi team, please find attached the agenda for tomorrow's sprint planning "
            "meeting at 10:00 AM in Conference Room B."
        )
        res = predict_email(email)
        self.assertEqual(res["prediction"], "SAFE / LEGITIMATE EMAIL")
        self.assertEqual(res["label"], 0)
        self.assertGreaterEqual(res["confidence"], 0.0)
        self.assertLessEqual(res["confidence"], 100.0)

    def test_2_suspicious_phishing_email(self) -> None:
        email = (
            "URGENT: Your bank account has been suspended due to unusual activity. "
            "Verify your password and SSN immediately to avoid account termination!"
        )
        res = predict_email(email)
        self.assertEqual(res["prediction"], "PHISHING EMAIL DETECTED")
        self.assertEqual(res["label"], 1)

    def test_3_email_with_suspicious_urls(self) -> None:
        email = (
            "Action Required: Your PayPal account is locked. Click here "
            "http://bit.ly/paypal-unlock-now or http://192.168.10.5/login to confirm."
        )
        res = predict_email(email)
        self.assertEqual(res["prediction"], "PHISHING EMAIL DETECTED")
        self.assertEqual(res["label"], 1)
        self.assertGreaterEqual(res["indicators"]["url_count"], 2)
        self.assertTrue(res["indicators"]["has_shortened_url"])

    def test_4_empty_email_raises_value_error(self) -> None:
        with self.assertRaises(ValueError):
            predict_email("")
        with self.assertRaises(ValueError):
            predict_email("   \n\t  ")
        with self.assertRaises(ValueError):
            predict_email(None)

    def test_5_ordinary_text_email(self) -> None:
        email = "Hey Jordan, are we still on for lunch at 12:30 PM today?"
        res = predict_email(email)
        self.assertEqual(res["prediction"], "SAFE / LEGITIMATE EMAIL")
        self.assertEqual(res["label"], 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)

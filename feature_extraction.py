"""
Feature Extraction Module for PHISHGUARD.

Extracts both TF-IDF textual features and domain-specific numerical/structural
indicators (suspicious keywords, URLs, shortened URLs, suspicious phrases,
urgency words, email length, and special character counts) without executing
or opening any URLs.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import MinMaxScaler

# URL regex pattern (matches http/https, www., and IP-based URLs)
URL_PATTERN = re.compile(
    r"(?:https?://[^\s<>\"'()]+|www\.[^\s<>\"'()]+|\b\d{1,3}(?:\.\d{1,3}){3}(?::\d+)?(?:/[^\s<>\"'()]*)?)",
    re.IGNORECASE,
)

SHORTENED_URL_DOMAINS = {
    "bit.ly",
    "tinyurl.com",
    "t.co",
    "goo.gl",
    "ow.ly",
    "is.gd",
    "buff.ly",
    "rebrand.ly",
    "cutt.ly",
    "rb.gy",
    "shorturl.at",
    "tiny.cc",
    "lnkd.in",
}

SUSPICIOUS_KEYWORDS = [
    "verify",
    "account",
    "suspended",
    "password",
    "login",
    "log in",
    "credential",
    "credentials",
    "bank",
    "wire",
    "invoice",
    "security",
    "unauthorized",
    "confirm",
    "ssn",
    "otp",
    "billing",
    "locked",
    "expire",
    "expires",
    "prize",
    "winner",
    "claim",
    "refund",
    "routing",
    "pin",
]

URGENCY_WORDS = [
    "urgent",
    "immediately",
    "asap",
    "act now",
    "within 24 hours",
    "within 48 hours",
    "12 hours",
    "final notice",
    "action required",
    "expires today",
    "limited time",
    "right away",
    "important notice",
]

SUSPICIOUS_PHRASES = [
    "verify your account",
    "click here",
    "reset your password",
    "confirm your identity",
    "unusual activity",
    "account has been suspended",
    "update your payment",
    "claim your reward",
    "log in immediately",
    "unusual sign-in",
    "temporarily frozen",
    "avoid account termination",
    "submit your bank",
    "recovery phrase",
]

SPECIAL_CHARS_PATTERN = re.compile(r"[!@#$%^&*()_+\-=\[\]{}|;:'\",.<>?/\\~`]")


def extract_urls(text: str) -> List[str]:
    """Safely extract URLs from email text without fetching or executing them."""
    if not isinstance(text, str) or not text:
        return []
    return URL_PATTERN.findall(text)


def has_shortened_url(urls: List[str]) -> bool:
    """Check whether any extracted URL uses a known URL-shortening domain."""
    for url in urls:
        lower_url = url.lower()
        for domain in SHORTENED_URL_DOMAINS:
            if f"://{domain}/" in lower_url or lower_url.startswith(f"{domain}/") or f".{domain}/" in lower_url:
                return True
    return False


def _match_terms(text: str, terms: List[str]) -> List[str]:
    """Return sorted unique terms found as whole-word/phrase matches in text."""
    if not text:
        return []
    lower_text = text.lower()
    matched = []
    for term in terms:
        pattern = r"\b" + re.escape(term.lower()) + r"\b"
        if re.search(pattern, lower_text):
            matched.append(term)
    return sorted(set(matched))


def detect_suspicious_keywords(text: str) -> List[str]:
    """Detect suspicious security/financial/phishing keywords."""
    return _match_terms(text, SUSPICIOUS_KEYWORDS)


def detect_urgency_words(text: str) -> List[str]:
    """Detect urgency-related words and time-pressure expressions."""
    return _match_terms(text, URGENCY_WORDS)


def detect_suspicious_phrases(text: str) -> List[str]:
    """Detect common social-engineering / phishing phrases."""
    return _match_terms(text, SUSPICIOUS_PHRASES)


def extract_numerical_features(text: str) -> List[float]:
    """
    Compute numerical feature vector for a single email string.

    Features:
        0: email text length
        1: word count
        2: URL count
        3: has URL (0 or 1)
        4: has shortened URL (0 or 1)
        5: suspicious keyword count
        6: suspicious phrase count
        7: urgency word count
        8: special character count
        9: exclamation mark count
        10: uppercase character ratio
    """
    safe_text = text if isinstance(text, str) else ""
    urls = extract_urls(safe_text)
    shortened = 1.0 if has_shortened_url(urls) else 0.0
    keywords = detect_suspicious_keywords(safe_text)
    phrases = detect_suspicious_phrases(safe_text)
    urgency = detect_urgency_words(safe_text)
    special_chars = SPECIAL_CHARS_PATTERN.findall(safe_text)

    letters = [ch for ch in safe_text if ch.isalpha()]
    uppercase_ratio = (
        sum(1 for ch in letters if ch.isupper()) / len(letters) if letters else 0.0
    )

    return [
        float(len(safe_text)),
        float(len(safe_text.split())),
        float(len(urls)),
        1.0 if urls else 0.0,
        shortened,
        float(len(keywords)),
        float(len(phrases)),
        float(len(urgency)),
        float(len(special_chars)),
        float(safe_text.count("!")),
        float(uppercase_ratio),
    ]


class NumericalFeatureTransformer(BaseEstimator, TransformerMixin):
    """Scikit-learn compatible transformer that extracts numerical email features."""

    def fit(self, X: Any, y: Any = None) -> "NumericalFeatureTransformer":
        return self

    def transform(self, X: Any) -> np.ndarray:
        features = [extract_numerical_features(item) for item in X]
        return np.array(features, dtype=np.float64)


def build_feature_pipeline(max_features: int = 5000) -> FeatureUnion:
    """
    Build a combined feature extraction pipeline merging TF-IDF n-grams
    with scaled numerical/structural features.
    """
    tfidf = TfidfVectorizer(
        max_features=max_features,
        ngram_range=(1, 2),
        stop_words="english",
        sublinear_tf=True,
    )

    numerical_pipeline = Pipeline(
        steps=[
            ("extractor", NumericalFeatureTransformer()),
            ("scaler", MinMaxScaler()),
        ]
    )

    return FeatureUnion(
        transformer_list=[
            ("tfidf", tfidf),
            ("numerical", numerical_pipeline),
        ]
    )


def analyze_email_indicators(text: str) -> Dict[str, Any]:
    """
    Extract human-readable warning indicators for UI display and explanations.
    """
    safe_text = text if isinstance(text, str) else ""
    urls = extract_urls(safe_text)
    shortened = has_shortened_url(urls)
    keywords = detect_suspicious_keywords(safe_text)
    phrases = detect_suspicious_phrases(safe_text)
    urgency = detect_urgency_words(safe_text)
    special_chars_count = len(SPECIAL_CHARS_PATTERN.findall(safe_text))

    warnings: List[str] = []
    if urls:
        warnings.append(f"Contains {len(urls)} URL(s) — verify destination domains before clicking.")
    if shortened:
        warnings.append("Contains shortened URL(s), which can obscure the true destination.")
    if urgency:
        warnings.append(f"Uses urgency language ({', '.join(urgency[:5])}) to pressure quick action.")
    if phrases:
        warnings.append(f"Contains common phishing phrase(s): {', '.join(phrases[:5])}.")
    if keywords:
        warnings.append(f"Contains sensitive/high-risk keywords: {', '.join(keywords[:8])}.")
    if safe_text.count("!") >= 2:
        warnings.append("Uses multiple exclamation marks, a common social-engineering cue.")

    return {
        "text_length": len(safe_text),
        "word_count": len(safe_text.split()),
        "urls": urls,
        "url_count": len(urls),
        "has_shortened_url": shortened,
        "suspicious_keywords": keywords,
        "suspicious_phrases": phrases,
        "urgency_words": urgency,
        "special_char_count": special_chars_count,
        "warnings": warnings,
    }

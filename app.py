"""
PHISHGUARD – AI Phishing Email Detection System

Streamlit cybersecurity dashboard with dark navy & blue styling, real-time
local email analysis, model performance metrics, and project documentation.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import pandas as pd
import streamlit as st

from predict import load_artifacts, load_model_metrics, predict_email

BASE_DIR = Path(__file__).resolve().parent
CM_PLOT_PATH = BASE_DIR / "visualizations" / "confusion_matrix.png"
COMPARISON_PLOT_PATH = BASE_DIR / "visualizations" / "model_comparison.png"

SAMPLE_PHISHING_EMAIL = (
    "URGENT: Your bank account has been suspended due to unusual sign-in activity. "
    "Verify your account immediately at http://bit.ly/3xVerifyBank or your access "
    "will be permanently locked within 24 hours. Confirm your password and OTP now!"
)

SAMPLE_LEGITIMATE_EMAIL = (
    "Hi team, please find attached the agenda for tomorrow's sprint planning "
    "meeting at 10:00 AM in Conference Room B. Let me know if you would like to "
    "add any items before we begin."
)

st.set_page_config(
    page_title="PHISHGUARD – AI Phishing Email Detection System",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
    /* Global Dark Navy & Blue Cybersecurity Theme */
    .stApp {
        background: linear-gradient(160deg, #060B19 0%, #0A1128 45%, #0F172A 100%);
        color: #E2E8F0;
        font-family: 'Inter', 'Segoe UI', system-ui, -apple-system, sans-serif;
    }

    section[data-testid="stSidebar"] {
        background-color: #070D1F;
        border-right: 1px solid #1E293B;
    }

    h1, h2, h3, h4 {
        color: #F8FAFC !important;
        letter-spacing: -0.01em;
    }

    /* Hero Banner */
    .hero-card {
        background: linear-gradient(135deg, #0F172A 0%, #172554 100%);
        border: 1px solid #1E40AF;
        border-radius: 14px;
        padding: 1.6rem 1.8rem;
        margin-bottom: 1.4rem;
        box-shadow: 0 10px 30px rgba(2, 6, 23, 0.55);
    }

    .hero-title {
        font-size: 1.85rem;
        font-weight: 800;
        color: #F8FAFC;
        margin-bottom: 0.35rem;
    }

    .hero-subtitle {
        font-size: 0.98rem;
        color: #93C5FD;
        margin: 0;
    }

    /* Metric Cards */
    .metric-card {
        background-color: #0F172A;
        border: 1px solid #1E293B;
        border-top: 3px solid #38BDF8;
        border-radius: 12px;
        padding: 1.1rem 1.2rem;
        box-shadow: 0 4px 16px rgba(2, 6, 23, 0.35);
        margin-bottom: 0.8rem;
    }

    .metric-label {
        font-size: 0.8rem;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: #94A3B8;
        margin-bottom: 0.3rem;
    }

    .metric-value {
        font-size: 1.55rem;
        font-weight: 700;
        color: #38BDF8;
    }

    /* Prediction Banners */
    .result-phishing {
        background: linear-gradient(135deg, #450A0A 0%, #7F1D1D 100%);
        border: 1px solid #EF4444;
        border-radius: 12px;
        padding: 1.25rem 1.5rem;
        color: #FEE2E2;
        margin-top: 1rem;
        margin-bottom: 1rem;
    }

    .result-safe {
        background: linear-gradient(135deg, #052E16 0%, #064E3B 100%);
        border: 1px solid #10B981;
        border-radius: 12px;
        padding: 1.25rem 1.5rem;
        color: #D1FAE5;
        margin-top: 1rem;
        margin-bottom: 1rem;
    }

    .result-title {
        font-size: 1.35rem;
        font-weight: 800;
        margin-bottom: 0.3rem;
    }

    /* Info / Indicator Cards */
    .info-card {
        background-color: #0F172A;
        border: 1px solid #1E293B;
        border-radius: 12px;
        padding: 1.15rem 1.35rem;
        margin-bottom: 1rem;
    }

    .pill {
        display: inline-block;
        background-color: #1E293B;
        border: 1px solid #38BDF8;
        color: #BAE6FD;
        padding: 0.22rem 0.65rem;
        border-radius: 999px;
        font-size: 0.82rem;
        margin: 0.2rem 0.25rem 0.2rem 0;
    }

    /* Primary Button */
    div.stButton > button[kind="primary"] {
        background: linear-gradient(90deg, #0284C7 0%, #2563EB 100%);
        color: #FFFFFF;
        border: none;
        border-radius: 8px;
        font-weight: 700;
        padding: 0.6rem 1.4rem;
        letter-spacing: 0.03em;
    }

    div.stButton > button[kind="primary"]:hover {
        background: linear-gradient(90deg, #0EA5E9 0%, #3B82F6 100%);
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


@st.cache_resource
def get_model_artifacts():
    """Load trained model and feature pipeline once per session."""
    return load_artifacts()


def render_metric_card(label: str, value: str) -> None:
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-label">{label}</div>
            <div class="metric-value">{value}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_home_dashboard(metrics: Dict[str, Any]) -> None:
    st.markdown(
        """
        <div class="hero-card">
            <div class="hero-title">🛡️ PHISHGUARD – AI Phishing Email Detection System</div>
            <p class="hero-subtitle">
                Machine Learning cybersecurity system analyzing email text, URLs, shortened links,
                and social-engineering cues to classify Phishing vs. Safe emails locally.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if not metrics:
        st.warning(
            "Model metrics not found. Run `python train_model.py` in PowerShell to train "
            "the models and generate evaluation metrics."
        )
        return

    dataset_info = metrics.get("dataset", {})
    if dataset_info.get("is_demo_fallback"):
        st.info(
            "Dataset Notice: Currently using the clearly labelled **Demonstration Fallback Dataset** "
            "because the public dataset could not be downloaded in this environment."
        )

    selected_name = metrics.get("selected_model", "N/A")
    selected_metrics = metrics.get("models", {}).get(selected_name, {})

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        render_metric_card("Total Training Records", str(metrics.get("train_records", "N/A")))
    with col2:
        render_metric_card("Selected ML Algorithm", selected_name)
    with col3:
        acc = selected_metrics.get("accuracy", 0.0) * 100
        render_metric_card("Test Accuracy", f"{acc:.2f}%")
    with col4:
        f1 = selected_metrics.get("f1_score", 0.0) * 100
        render_metric_card("Test F1-Score", f"{f1:.2f}%")

    col_a, col_b = st.columns(2)
    with col_a:
        prec = selected_metrics.get("precision", 0.0) * 100
        render_metric_card("Precision", f"{prec:.2f}%")
    with col_b:
        rec = selected_metrics.get("recall", 0.0) * 100
        render_metric_card("Recall", f"{rec:.2f}%")

    st.markdown(
        f"""
        <div class="info-card">
            <h4>Dataset & Pipeline Summary</h4>
            <ul>
                <li><strong>Source:</strong> {dataset_info.get("dataset_source", "Local CSV")}</li>
                <li><strong>Total Cleaned Records:</strong> {metrics.get("total_records", "N/A")}
                    (Phishing: {dataset_info.get("phishing_count", "N/A")},
                     Safe: {dataset_info.get("safe_count", "N/A")})</li>
                <li><strong>Train / Test Split:</strong> {metrics.get("train_records", "N/A")} / {metrics.get("test_records", "N/A")} (Stratified 80/20, reproducible <code>random_state=42</code>)</li>
                <li><strong>Privacy & Safety:</strong> All email analysis runs 100% locally. URLs are never fetched or opened.</li>
            </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_email_detection() -> None:
    st.header("🔍 Email Detection")
    st.write(
        "Paste an email below to inspect its text, URLs, and linguistic indicators. "
        "All processing stays strictly local on your machine."
    )

    if "email_input" not in st.session_state:
        st.session_state["email_input"] = ""

    btn_col1, btn_col2, btn_col3 = st.columns([1, 1, 3])
    with btn_col1:
        if st.button("Load Phishing Sample"):
            st.session_state["email_input"] = SAMPLE_PHISHING_EMAIL
    with btn_col2:
        if st.button("Load Legitimate Sample"):
            st.session_state["email_input"] = SAMPLE_LEGITIMATE_EMAIL

    email_text = st.text_area(
        "Email Content",
        key="email_input",
        height=220,
        placeholder="Paste the full email subject and body here...",
    )

    analyze_clicked = st.button("ANALYZE EMAIL", type="primary")

    if analyze_clicked:
        if not email_text or not email_text.strip():
            st.error("Please enter or paste email content before clicking ANALYZE EMAIL.")
            return

        try:
            model, pipeline = get_model_artifacts()
            result = predict_email(email_text, model=model, pipeline=pipeline)
        except FileNotFoundError as exc:
            st.error(str(exc))
            return
        except ValueError as exc:
            st.warning(str(exc))
            return
        except Exception:
            st.error("An unexpected error occurred while analyzing the email.")
            return

        prediction = result["prediction"]
        confidence = result["confidence"]
        indicators = result["indicators"]

        if result["label"] == 1:
            st.markdown(
                f"""
                <div class="result-phishing">
                    <div class="result-title">🚨 {prediction}</div>
                    <div>
                        <strong>Model Confidence:</strong> {confidence:.2f}%
                        <em>(Statistical model confidence — not a 100% guarantee; always verify suspicious messages independently.)</em>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f"""
                <div class="result-safe">
                    <div class="result-title">✅ {prediction}</div>
                    <div>
                        <strong>Model Confidence:</strong> {confidence:.2f}%
                        <em>(Statistical model confidence — a safe prediction does NOT guarantee an email is harmless. Stay cautious with unexpected links or attachments.)</em>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        # Breakdown columns
        col1, col2 = st.columns(2)
        with col1:
            st.subheader("🔑 Suspicious Keywords Detected")
            keywords = indicators.get("suspicious_keywords", [])
            if keywords:
                pills_html = "".join(f'<span class="pill">{kw}</span>' for kw in keywords)
                st.markdown(pills_html, unsafe_allow_html=True)
            else:
                st.write("No high-risk phishing keywords detected.")

            st.subheader("⏱️ Urgency & Phishing Phrases")
            urgency = indicators.get("urgency_words", [])
            phrases = indicators.get("suspicious_phrases", [])
            if urgency or phrases:
                combined = urgency + phrases
                pills_html = "".join(f'<span class="pill">{item}</span>' for item in combined)
                st.markdown(pills_html, unsafe_allow_html=True)
            else:
                st.write("No urgency cues or common phishing phrases detected.")

        with col2:
            st.subheader("🔗 URLs Detected (Non-Clickable)")
            urls = indicators.get("urls", [])
            if urls:
                st.caption("Displayed as plain code text for safety — links are never opened.")
                for url in urls:
                    st.code(url, language=None)
                if indicators.get("has_shortened_url"):
                    st.warning("Shortened URL domain detected (e.g., bit.ly, tinyurl.com).")
            else:
                st.write("No URLs detected in the email text.")

            st.subheader("📊 Structural Features")
            st.write(
                f"- **Character Length:** {indicators.get('text_length', 0)}\n"
                f"- **Word Count:** {indicators.get('word_count', 0)}\n"
                f"- **URL Count:** {indicators.get('url_count', 0)}\n"
                f"- **Special Characters:** {indicators.get('special_char_count', 0)}"
            )

        st.subheader("⚠️ Warning Indicator Explanations")
        warnings = indicators.get("warnings", [])
        if warnings:
            for item in warnings:
                st.markdown(f"- {item}")
        else:
            st.write(
                "No major heuristic warning indicators were triggered. The prediction is "
                "based on combined TF-IDF text patterns and structural features."
            )


def render_model_performance(metrics: Dict[str, Any]) -> None:
    st.header("📈 Model Performance")

    if not metrics:
        st.warning("No evaluation metrics found. Run `python train_model.py` first.")
        return

    selected_model = metrics.get("selected_model", "N/A")
    st.success(f"Selected Best Model: **{selected_model}**")

    models_data = metrics.get("models", {})
    rows = []
    for name, m in models_data.items():
        rows.append(
            {
                "Model": name,
                "Accuracy (%)": round(m["accuracy"] * 100, 2),
                "Precision (%)": round(m["precision"] * 100, 2),
                "Recall (%)": round(m["recall"] * 100, 2),
                "F1-Score (%)": round(m["f1_score"] * 100, 2),
            }
        )

    if rows:
        st.subheader("Algorithm Comparison Table")
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Confusion Matrix")
        if CM_PLOT_PATH.exists():
            st.image(str(CM_PLOT_PATH), use_container_width=True)
        else:
            st.info("Confusion matrix image not found. Run `python train_model.py`.")

    with col2:
        st.subheader("Model Comparison Chart")
        if COMPARISON_PLOT_PATH.exists():
            st.image(str(COMPARISON_PLOT_PATH), use_container_width=True)
        else:
            st.info("Model comparison chart not found. Run `python train_model.py`.")

    selected_metrics = models_data.get(selected_model, {})
    report_text = selected_metrics.get("classification_report_text")
    if report_text:
        st.subheader(f"Classification Report ({selected_model})")
        st.code(report_text, language=None)


def render_about_project() -> None:
    st.header("ℹ️ About Project")
    st.markdown(
        """
        ### What Are Phishing Emails?
        Phishing emails are fraudulent messages designed to deceive recipients into revealing
        sensitive information such as passwords, banking credentials, one-time passcodes (OTPs),
        or credit card numbers, or into clicking malicious links and downloading malware.

        ### Why Is Phishing Detection Important?
        Phishing remains one of the most common initial attack vectors for credential theft,
        business email compromise (BEC), and ransomware. Automated detection helps flag suspicious
        messages before users interact with harmful links or urgent social-engineering requests.

        ### How Machine Learning Helps
        Instead of relying on static keyword blocklists alone, **PHISHGUARD** combines:
        - **TF-IDF (Term Frequency–Inverse Document Frequency)** n-gram features to capture
          contextual word and phrase patterns across legitimate and phishing emails.
        - **Numerical & Structural Features** such as URL count, shortened URL presence,
          suspicious keywords, urgency phrases, email length, and special character counts.
        - **Supervised Classification** comparing **Logistic Regression** and
          **Multinomial Naive Bayes** on a stratified, leakage-free train/test split.

        ### Technologies Used
        - **Language:** Python 3
        - **Machine Learning:** Scikit-learn, TF-IDF Vectorizer, Logistic Regression, Multinomial Naive Bayes, Joblib
        - **Data & Visualization:** Pandas, NumPy, Matplotlib, Seaborn
        - **Web Interface:** Streamlit

        ### Project Workflow
        1. **Data Collection & Cleaning (`data_preprocessing.py`)**: Load dataset, remove missing/duplicate rows, normalize labels (`0 = Safe`, `1 = Phishing`), and perform a stratified 80/20 split.
        2. **Feature Engineering (`feature_extraction.py`)**: Extract TF-IDF vectors alongside MinMax-scaled numerical email indicators.
        3. **Training & Selection (`train_model.py`)**: Train both models on training data only, evaluate on the held-out test set, select the higher-performing model, and save artifacts + plots.
        4. **Local Inference & UI (`predict.py`, `app.py`)**: Load saved Joblib artifacts to analyze pasted emails safely and locally.
        """
    )


def main() -> None:
    st.sidebar.title("🛡️ PHISHGUARD")
    st.sidebar.caption("AI Phishing Email Detection")

    page = st.sidebar.radio(
        "Navigation",
        [
            "Home Dashboard",
            "Email Detection",
            "Model Performance",
            "About Project",
        ],
    )

    st.sidebar.markdown("---")
    st.sidebar.markdown(
        "**Security Guarantee:**\n"
        "- 100% local processing\n"
        "- No external requests on email text\n"
        "- URLs are never executed or opened"
    )

    metrics = load_model_metrics()

    if page == "Home Dashboard":
        render_home_dashboard(metrics)
    elif page == "Email Detection":
        render_email_detection()
    elif page == "Model Performance":
        render_model_performance(metrics)
    elif page == "About Project":
        render_about_project()


if __name__ == "__main__":
    main()

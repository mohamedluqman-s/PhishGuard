"""
Data Preprocessing Module for PHISHGUARD.

Handles downloading a publicly available phishing email dataset (with a clearly
labelled demonstration fallback if offline), cleaning missing/duplicate records,
normalizing labels, avoiding data leakage via reproducible stratified splitting,
and saving the cleaned dataset locally.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Dict, Tuple

import pandas as pd
from sklearn.model_selection import train_test_split

# Configure module logger without logging sensitive email bodies
logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent
DATASET_DIR = BASE_DIR / "dataset"
RAW_DATASET_PATH = DATASET_DIR / "raw_phishing_emails.csv"
CLEANED_DATASET_PATH = DATASET_DIR / "phishing_emails.csv"

# Publicly available mirror of the Phishing Email Dataset
PUBLIC_DATASET_URL = (
    "https://huggingface.co/datasets/sahith002/phishing-email-dataset/"
    "resolve/main/Phishing_Email.csv"
)

TEXT_COL_CANDIDATES = [
    "email_text",
    "Email Text",
    "text",
    "body",
    "message",
    "content",
    "Email",
]

LABEL_COL_CANDIDATES = [
    "label",
    "Email Type",
    "class",
    "is_phishing",
    "target",
    "category",
    "Safety",
]


def _build_demo_records() -> list[dict[str, str]]:
    """Return a clearly labelled demonstration dataset for offline fallback."""
    phishing_samples = [
        "URGENT: Your bank account has been suspended due to unusual activity. Verify your account immediately at http://bit.ly/3xVerifyBank or lose access within 24 hours.",
        "Action Required: Your PayPal password will expire today. Click here https://tinyurl.com/paypal-reset-now to confirm your identity and update your billing details.",
        "Final Notice: Unauthorized login attempt detected on your Microsoft 365 account. Log in immediately at http://192.168.45.12/login-verify to secure your credentials.",
        "Congratulations! You have been selected as a winner of a $1,000 gift card. Claim your reward right away at http://ow.ly/claim-prize-2026 before the limited time offer expires.",
        "Security Alert: Your Netflix payment failed. Update your payment information ASAP at http://rebrand.ly/netflix-billing-fix to avoid account termination.",
        "Dear Customer, Your Apple ID is locked for security reasons. Confirm your SSN and password at http://apple-support-verify-login.example.com/auth within 48 hours.",
        "URGENT WIRE TRANSFER REQUEST: Please process the attached invoice immediately and send funds to the new vendor bank account. Do not call to verify, act now!",
        "Your Amazon Prime order #982341 could not be delivered. Verify your address and credit card details here: http://cutt.ly/amazon-redeliver",
        "IT Helpdesk Warning: Mailbox quota exceeded! Reset your password immediately at https://is.gd/mail-quota-reset or your incoming emails will be blocked.",
        "IRS Tax Refund Notification: You are eligible for a $2,450 refund. Submit your bank routing number and OTP at http://tax-refund-claim.example.net/form.",
        "Important Notice: Suspicious sign-in from unknown device. Verify your account credentials now: https://rb.gy/sec-check-99",
        "Your Chase Bank debit card has been temporarily frozen. Click here to unlock: http://chase-verify-security.example.org/unlock",
        "HR Department: Mandatory salary adjustment form. Log in with your corporate credentials at http://tinyurl.com/hr-salary-update within 24 hours.",
        "DHL Express: Your parcel is held at customs. Pay the $3.99 clearance fee immediately at http://dhl-parcel-fee.example.com/pay",
        "Crypto Wallet Alert: Unusual withdrawal detected! Cancel transaction now by entering your recovery phrase at http://bit.ly/wallet-cancel-tx",
        "Facebook Security: Someone tried to access your account. Confirm your identity immediately at https://shorturl.at/fb-sec-check",
        "Dear Valued User, Your Dropbox storage is full and files will be deleted in 12 hours. Upgrade via http://dropbox-renew-now.example.com",
        "Bank of America: Action required! Confirm your ATM PIN and online banking password at http://boa-secure-auth.example.net",
        "DocuSign Alert: You have an urgent wire agreement awaiting signature. Review at http://ow.ly/docusign-urgent-doc",
        "LinkedIn Security Notice: Unusual activity detected. Verify your account right away at http://tinyurl.com/linkedin-verify-acc",
        "Netflix: Account suspended! Update billing details within 24 hours at http://netflix-billing-alert.example.com",
        "Google Workspace Admin: Your password expires today. Reset immediately at http://bit.ly/gsuite-pass-reset",
        "You won an iPhone 16 Pro! Claim your prize now by paying shipping at http://is.gd/win-iphone-now",
        "Wells Fargo Alert: Unauthorized wire transfer initiated. Cancel immediately at http://wf-cancel-wire.example.com/login",
        "PayPal: Your account is limited due to suspicious activity. Verify your identity here: http://rebrand.ly/pp-limit-lift",
        "Microsoft Account: Unusual sign-in detected from Moscow. Secure your account ASAP at http://ms-account-protect.example.org",
        "FedEx Delivery Notice: Address incomplete. Update delivery details at http://cutt.ly/fedex-track-fix",
        "Urgent: Your domain registration expires today! Renew immediately at http://domain-renew-urgent.example.com to prevent website shutdown.",
        "Instagram Copyright Violation: Your account will be deleted in 24 hours unless you appeal at http://tinyurl.com/ig-appeal-form",
        "Stripe Billing: Failed payout detected. Re-enter your bank credentials immediately at http://stripe-payout-fix.example.net",
    ]

    legitimate_samples = [
        "Hi team, please find attached the agenda for tomorrow's weekly sprint planning meeting at 10:00 AM in Conference Room B.",
        "Hello Sarah, thank you for submitting your quarterly expense report. Finance has approved the reimbursement and it will appear in Friday's payroll.",
        "Reminder: The Python 3.14 upgrade maintenance window is scheduled for Saturday from 2:00 AM to 4:00 AM UTC. No action is needed from your side.",
        "Hi Alex, could you review the pull request for the feature extraction module when you have a moment? Let me know if you have any feedback.",
        "Thank you for your order with BookStore! Your receipt #44120 is attached, and your books are scheduled to arrive on Thursday.",
        "Dear subscribers, welcome to our monthly engineering newsletter. This month we cover unit testing best practices and clean code architecture.",
        "Hi Mom, I arrived safely at the airport and will be heading to the hotel shortly. Talk to you tonight!",
        "Good morning, please note that the office will be closed next Monday for the public holiday. Regular hours resume Tuesday.",
        "Hello Dr. Patel, I am writing to confirm my dental appointment scheduled for Wednesday, May 14 at 3:30 PM.",
        "Hi team, the Q3 product roadmap slides have been uploaded to the shared internal drive for your review ahead of Thursday's town hall.",
        "Thank you for registering for the PyCon regional workshop. Your seat is confirmed. Please bring your laptop with Python installed.",
        "Hey Jordan, are we still on for lunch at 12:30 PM today? Let me know if you want to try the new cafe down the street.",
        "Dear customer, your monthly electricity statement for April is now ready to view in your online utility portal.",
        "Hi Maya, I've updated the unit tests for the preprocessing pipeline and all 14 checks are passing locally.",
        "Subject: Project Status Update. We completed the data cleaning milestone ahead of schedule and will begin model training tomorrow morning.",
        "Hello, thank you for contacting customer support. Your ticket #88912 has been assigned to a specialist who will reply within two business days.",
        "Hi everyone, please remember to submit your timesheets by 5:00 PM this Friday.",
        "Dear member, your local library book 'Designing Data-Intensive Applications' is due for return next Tuesday.",
        "Hi David, thanks for sending over the conference notes. The section on TF-IDF vectorization was especially helpful.",
        "Welcome to GitHub! You have successfully created a new repository for your machine learning internship project.",
        "Hi Lisa, can we reschedule our 1:1 sync from 2:00 PM to 3:30 PM tomorrow? Thanks!",
        "Your flight itinerary for trip #FL902 is confirmed. Check-in opens 24 hours before departure through the airline's official app.",
        "Hello team, here are the meeting minutes from today's architecture review, including the action items we agreed upon.",
        "Hi Sam, I just pushed the updated README documentation with the PowerShell setup instructions.",
        "Thank you for attending today's webinar on cybersecurity awareness. A recording will be shared with registered attendees next week.",
        "Good afternoon, please let me know which datasets you would like included in next week's data science benchmark.",
        "Hi Rachel, happy birthday! Wishing you a wonderful year ahead.",
        "Your monthly cloud usage summary is available. Total spend this month is within your configured budget.",
        "Hello, I am following up on the internship evaluation form we discussed last week. Please let me know if you need any additional details.",
        "Hi Tom, the coffee machine on the third floor has been repaired and is working again.",
    ]

    records = [{"email_text": text, "label": 1} for text in phishing_samples]
    records.extend({"email_text": text, "label": 0} for text in legitimate_samples)
    return records


def download_dataset(output_path: Path = RAW_DATASET_PATH, timeout: int = 20) -> Tuple[bool, str]:
    """
    Attempt to download a publicly available phishing email dataset.

    Returns:
        Tuple of (success_flag, source_description).
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        import requests

        response = requests.get(PUBLIC_DATASET_URL, timeout=timeout)
        response.raise_for_status()
        output_path.write_bytes(response.content)
        logger.info("Downloaded public phishing dataset to %s", output_path)
        return True, f"Public Dataset ({PUBLIC_DATASET_URL})"
    except Exception as exc:
        logger.warning("Could not download public dataset: %s", exc)
        return False, f"Demonstration Fallback Dataset (download unavailable: {exc})"


def create_demo_dataset(output_path: Path = RAW_DATASET_PATH) -> Path:
    """Create and save a clearly labelled demonstration dataset as an offline fallback."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(_build_demo_records())
    df.to_csv(output_path, index=False, encoding="utf-8")
    return output_path


def detect_columns(df: pd.DataFrame) -> Tuple[str, str]:
    """Identify the email text column and classification label column."""
    cols_lower = {col.lower().strip(): col for col in df.columns}

    text_col = None
    for candidate in TEXT_COL_CANDIDATES:
        if candidate.lower() in cols_lower:
            text_col = cols_lower[candidate.lower()]
            break

    label_col = None
    for candidate in LABEL_COL_CANDIDATES:
        if candidate.lower() in cols_lower:
            label_col = cols_lower[candidate.lower()]
            break

    if text_col is None or label_col is None:
        raise ValueError(
            f"Could not identify text/label columns from available columns: {list(df.columns)}"
        )

    return text_col, label_col


def normalize_label(value: object) -> int:
    """Convert raw label values into consistent binary integers (1=Phishing, 0=Safe)."""
    if pd.isna(value):
        raise ValueError("Label value cannot be NaN.")

    if isinstance(value, (int, float)) and not isinstance(value, bool):
        int_val = int(value)
        if int_val in (0, 1):
            return int_val

    text_val = str(value).strip().lower()
    phishing_tokens = {"1", "phishing", "phishing email", "spam", "malicious", "fraud", "true"}
    safe_tokens = {"0", "safe", "safe email", "legitimate", "ham", "benign", "false"}

    if text_val in phishing_tokens:
        return 1
    if text_val in safe_tokens:
        return 0

    raise ValueError(f"Unrecognized label value: {value!r}")


def clean_email_text(text: object) -> str:
    """Normalize whitespace and ensure string type for email text."""
    if text is None or (isinstance(text, float) and pd.isna(text)):
        return ""
    cleaned = str(text).strip()
    cleaned = re.sub(r"\s+", " ", cleaned)
    return cleaned


def load_and_clean_dataset(
    raw_path: Path = RAW_DATASET_PATH,
    cleaned_path: Path = CLEANED_DATASET_PATH,
    allow_download: bool = True,
) -> Tuple[pd.DataFrame, Dict[str, object]]:
    """
    Load dataset, clean missing/duplicate records, normalize labels, and save cleaned CSV.

    Returns:
        Tuple of (cleaned DataFrame with columns ['email_text', 'label'], metadata dict).
    """
    dataset_source = "Existing Local Dataset"
    is_demo_fallback = False

    if not raw_path.exists():
        downloaded = False
        if allow_download:
            downloaded, source_msg = download_dataset(raw_path)
            dataset_source = source_msg
        if not downloaded:
            create_demo_dataset(raw_path)
            is_demo_fallback = True
            if allow_download:
                dataset_source = (
                    "Demonstration Fallback Dataset (public dataset download failed in current environment)"
                )
            else:
                dataset_source = "Demonstration Fallback Dataset (offline mode)"

    try:
        df_raw = pd.read_csv(raw_path, encoding="utf-8")
    except UnicodeDecodeError:
        df_raw = pd.read_csv(raw_path, encoding="latin-1")

    initial_rows = len(df_raw)
    text_col, label_col = detect_columns(df_raw)

    df = df_raw[[text_col, label_col]].copy()
    df.columns = ["email_text", "label"]

    # Drop rows with missing text or label
    df = df.dropna(subset=["email_text", "label"])
    df["email_text"] = df["email_text"].apply(clean_email_text)
    df = df[df["email_text"].str.len() > 0]

    # Normalize labels consistently
    valid_rows = []
    for _, row in df.iterrows():
        try:
            norm_lbl = normalize_label(row["label"])
            valid_rows.append({"email_text": row["email_text"], "label": norm_lbl})
        except ValueError:
            continue

    df_clean = pd.DataFrame(valid_rows)
    if df_clean.empty:
        raise ValueError("Dataset has no valid rows after cleaning and label normalization.")

    # Remove duplicate email texts
    before_dedup = len(df_clean)
    df_clean = df_clean.drop_duplicates(subset=["email_text"]).reset_index(drop=True)
    duplicates_removed = before_dedup - len(df_clean)

    cleaned_path.parent.mkdir(parents=True, exist_ok=True)
    df_clean.to_csv(cleaned_path, index=False, encoding="utf-8")

    metadata: Dict[str, object] = {
        "dataset_source": dataset_source,
        "is_demo_fallback": is_demo_fallback,
        "initial_rows": int(initial_rows),
        "cleaned_rows": int(len(df_clean)),
        "duplicates_removed": int(duplicates_removed),
        "phishing_count": int((df_clean["label"] == 1).sum()),
        "safe_count": int((df_clean["label"] == 0).sum()),
        "cleaned_path": str(cleaned_path),
    }
    return df_clean, metadata


def split_dataset(
    df: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = 42,
) -> Tuple[pd.Series, pd.Series, pd.Series, pd.Series]:
    """
    Perform a reproducible stratified train/test split to avoid data leakage.
    """
    if "email_text" not in df.columns or "label" not in df.columns:
        raise ValueError("DataFrame must contain 'email_text' and 'label' columns.")

    X = df["email_text"]
    y = df["label"].astype(int)

    return train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    cleaned_df, meta = load_and_clean_dataset()
    print("Dataset preprocessing complete:")
    for key, val in meta.items():
        print(f"  {key}: {val}")
    X_train, X_test, y_train, y_test = split_dataset(cleaned_df)
    print(f"  train_size: {len(X_train)}, test_size: {len(X_test)}")

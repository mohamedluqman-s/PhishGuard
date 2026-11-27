# PHISHGUARD – AI Phishing Email Detection System

**PHISHGUARD** is an end-to-end Machine Learning and cybersecurity web application built with **Python 3**, **Scikit-learn**, and **Streamlit**. It analyzes email text, URLs, shortened links, and social-engineering cues to classify messages as **Phishing** or **Safe (Legitimate)** locally.

---

## 🌐 Live Demo

**Try PhishGuard online:**

[Launch PHISHGUARD – Live Website](https://phishguard-mohamedluqman.streamlit.app/)

## 💻 GitHub Repository

[View Source Code on GitHub](https://github.com/mohamedluqman-s/PhishGuard)

---
## Project Overview

Phishing emails use urgency, deceptive links, and social engineering to steal credentials or trigger unauthorized actions. **PHISHGUARD** combines **TF-IDF `(1, 2)`-gram text vectorization** with **MinMax-scaled structural and heuristic features** (URL counts, shortened URL detection, suspicious keywords, urgency phrases, text length, and special character counts) to detect phishing attempts without relying on static keyword blocklists alone.

## Features

- **Leakage-Free Preprocessing (`data_preprocessing.py`)**: Cleans missing/duplicate records, normalizes labels (`0 = Safe`, `1 = Phishing`), and performs a reproducible stratified 80/20 train/test split (`random_state=42`) prior to feature fitting.
- **Hybrid Feature Engineering (`feature_extraction.py`)**: Merges `TfidfVectorizer` (`max_features=5000`, `ngram_range=(1, 2)`) with 11 scaled numerical/structural features via `FeatureUnion`.
- **Model Comparison & Auto-Selection (`train_model.py`)**: Trains and evaluates **Logistic Regression** and **Multinomial Naive Bayes**, selects the higher-performing model by F1-score/Accuracy, and persists artifacts with **Joblib**.
- **Interactive Cybersecurity Dashboard (`app.py`)**:
  - **Home Dashboard**: Displays dataset statistics, selected algorithm, and live evaluation metrics.
  - **Email Detection**: Real-time local analysis with `ANALYZE EMAIL`, model confidence score (with safety disclaimer), detected keywords, non-clickable URLs, and warning explanations.
  - **Model Performance**: Displays comparison metrics, confusion matrix, comparison chart, and classification report.
  - **About Project**: Explains phishing threats, ML methodology, and workflow.
- **Privacy & Security First**: 100% local inference; never logs sensitive email content and never opens or executes URLs.

## Technologies Used

- **Language:** Python 3
- **Machine Learning:** Scikit-learn (`TfidfVectorizer`, `LogisticRegression`, `MultinomialNB`, `FeatureUnion`, `MinMaxScaler`), Joblib
- **Data Processing:** Pandas, NumPy
- **Visualization:** Matplotlib, Seaborn
- **Web Interface:** Streamlit
- **Testing:** `unittest` / `pytest`

## Dataset Source and Attribution

- **Source:** Publicly available Phishing Email Dataset mirrored on Hugging Face (`sahith002/phishing-email-dataset`, `Phishing_Email.csv`).
- **Raw Records:** `18,650` rows (`Email Text`, `Email Type`).
- **Cleaned Records (`dataset/phishing_emails.csv`):** `17,514` unique, non-empty emails after removing `1,117` duplicates and invalid/empty rows:
  - **Safe (`0`):** `10,977` emails
  - **Phishing (`1`):** `6,537` emails
- **Train / Test Split:** `14,011` training emails / `3,503` testing emails (stratified 80/20).
- **Offline Fallback:** If `dataset/raw_phishing_emails.csv` is absent and network download fails, `data_preprocessing.py` generates a clearly labelled demonstration fallback dataset.

## Installation Instructions (Windows PowerShell)

```powershell
# 1. Navigate to the project directory
cd C:\Users\moham\OneDrive\Pictures\Documents\Phishing-Email-Detection

# 2. (Optional) Create and activate a virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 3. Install required dependencies
pip install -r requirements.txt
```

## Training Instructions

```powershell
# Clean dataset, fit TF-IDF + numerical pipeline on training data,
# train & compare both models, and save artifacts + plots
python train_model.py
```

## Execution Instructions

### Run Automated Tests
```powershell
python -m unittest tests\test_model.py -v
```

### Launch the Streamlit Web Application
```powershell
python -m streamlit run app.py --browser.gatherUsageStats false
```
Then open **http://localhost:8501** in your browser.

## Model Evaluation Results

Evaluated on the held-out test set of **3,503** emails (`2,196` Safe, `1,307` Phishing):

| Model | Accuracy | Precision | Recall | F1-Score |
| :--- | :---: | :---: | :---: | :---: |
| **Logistic Regression (Selected)** | **97.89%** | **96.46%** | **97.93%** | **97.19%** |
| Multinomial Naive Bayes | 96.75% | 96.57% | 94.64% | 95.60% |

- **Logistic Regression Confusion Matrix:** `[[2149, 47], [27, 1280]]`

## Project Structure

```text
Phishing-Email-Detection/
│
├── .gitignore
├── app.py
├── data_preprocessing.py
├── feature_extraction.py
├── predict.py
├── train_model.py
├── requirements.txt
├── README.md
│
├── dataset/
│   ├── phishing_emails.csv
│   └── raw_phishing_emails.csv
│
├── models/
│   ├── feature_pipeline.pkl
│   ├── model_metrics.json
│   ├── phishing_model.pkl
│   └── tfidf_vectorizer.pkl
│
├── visualizations/
│   ├── confusion_matrix.png
│   └── model_comparison.png
│
└── tests/
    └── test_model.py
```

## Screenshots

- **Confusion Matrix:** ![Confusion Matrix](visualizations/confusion_matrix.png)
- **Model Comparison Chart:** ![Model Comparison](visualizations/model_comparison.png)

## Limitations

- Model confidence scores represent statistical probability estimates, not a 100% guarantee; a **SAFE / LEGITIMATE EMAIL** prediction does not guarantee an email is harmless.
- The current classifier analyzes email body/subject text and URLs without inspecting raw SMTP/email headers (SPF, DKIM, DMARC) or file attachments.
- Novel zero-day spear-phishing campaigns lacking typical linguistic or URL cues may require human verification.

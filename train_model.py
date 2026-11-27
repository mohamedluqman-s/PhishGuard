"""
Model Training & Evaluation Script for PHISHGUARD.

Trains and compares Logistic Regression and Multinomial Naive Bayes using
combined TF-IDF and numerical email features, evaluates both on a held-out
test set without data leakage, selects the best model, generates Seaborn/Matplotlib
visualizations, and persists all model artifacts with Joblib.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict

import joblib
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.naive_bayes import MultinomialNB

from data_preprocessing import load_and_clean_dataset, split_dataset
from feature_extraction import build_feature_pipeline

matplotlib.use("Agg")

logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
VIS_DIR = BASE_DIR / "visualizations"

MODEL_PATH = MODELS_DIR / "phishing_model.pkl"
TFIDF_PATH = MODELS_DIR / "tfidf_vectorizer.pkl"
PIPELINE_PATH = MODELS_DIR / "feature_pipeline.pkl"
METRICS_PATH = MODELS_DIR / "model_metrics.json"
CM_PLOT_PATH = VIS_DIR / "confusion_matrix.png"
COMPARISON_PLOT_PATH = VIS_DIR / "model_comparison.png"


def evaluate_model(
    model: Any,
    X_test_vec: Any,
    y_test: Any,
) -> Dict[str, Any]:
    """Compute evaluation metrics from actual model predictions on the test set."""
    y_pred = model.predict(X_test_vec)
    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
    report_dict = classification_report(
        y_test,
        y_pred,
        labels=[0, 1],
        target_names=["Safe (0)", "Phishing (1)"],
        output_dict=True,
        zero_division=0,
    )
    report_text = classification_report(
        y_test,
        y_pred,
        labels=[0, 1],
        target_names=["Safe (0)", "Phishing (1)"],
        zero_division=0,
    )

    return {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred, zero_division=0)),
        "recall": float(recall_score(y_test, y_pred, zero_division=0)),
        "f1_score": float(f1_score(y_test, y_pred, zero_division=0)),
        "confusion_matrix": cm.tolist(),
        "classification_report": report_dict,
        "classification_report_text": report_text,
    }


def save_confusion_matrix_plot(
    cm: np.ndarray,
    model_name: str,
    output_path: Path = CM_PLOT_PATH,
) -> None:
    """Generate and save a Seaborn/Matplotlib confusion matrix heatmap."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6.5, 5.2), facecolor="#0F172A")
    ax.set_facecolor("#0F172A")

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        cbar=True,
        xticklabels=["Safe (0)", "Phishing (1)"],
        yticklabels=["Safe (0)", "Phishing (1)"],
        annot_kws={"size": 13, "weight": "bold"},
        linewidths=1.5,
        linecolor="#1E293B",
        ax=ax,
    )

    ax.set_title(
        f"Confusion Matrix — {model_name}",
        color="#F8FAFC",
        fontsize=13,
        fontweight="bold",
        pad=14,
    )
    ax.set_xlabel("Predicted Label", color="#CBD5E1", fontsize=11, labelpad=10)
    ax.set_ylabel("Actual Label", color="#CBD5E1", fontsize=11, labelpad=10)
    ax.tick_params(colors="#E2E8F0", labelsize=10)

    cbar = ax.collections[0].colorbar
    if cbar is not None:
        cbar.ax.tick_params(colors="#E2E8F0")

    plt.tight_layout()
    fig.savefig(output_path, dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)


def save_model_comparison_plot(
    results: Dict[str, Dict[str, Any]],
    output_path: Path = COMPARISON_PLOT_PATH,
) -> None:
    """Generate and save a bar chart comparing Logistic Regression and Multinomial NB."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_names = ["accuracy", "precision", "recall", "f1_score"]
    display_names = ["Accuracy", "Precision", "Recall", "F1-Score"]
    model_names = list(results.keys())

    x = np.arange(len(metrics_names))
    width = 0.34

    fig, ax = plt.subplots(figsize=(8.0, 4.8), facecolor="#0F172A")
    ax.set_facecolor("#0F172A")

    colors = ["#38BDF8", "#818CF8"]
    for idx, model_name in enumerate(model_names):
        scores = [results[model_name][m] * 100.0 for m in metrics_names]
        offset = (idx - (len(model_names) - 1) / 2) * width
        bars = ax.bar(x + offset, scores, width, label=model_name, color=colors[idx % len(colors)])
        for bar in bars:
            height = bar.get_height()
            ax.annotate(
                f"{height:.1f}%",
                xy=(bar.get_x() + bar.get_width() / 2, height),
                xytext=(0, 4),
                textcoords="offset points",
                ha="center",
                va="bottom",
                color="#F8FAFC",
                fontsize=9,
                fontweight="bold",
            )

    ax.set_ylim(0, 112)
    ax.set_xticks(x)
    ax.set_xticklabels(display_names, color="#E2E8F0", fontsize=10)
    ax.set_ylabel("Score (%)", color="#CBD5E1", fontsize=11)
    ax.set_title(
        "Model Performance Comparison (Test Set)",
        color="#F8FAFC",
        fontsize=13,
        fontweight="bold",
        pad=14,
    )
    ax.tick_params(axis="y", colors="#CBD5E1")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#334155")
    ax.spines["bottom"].set_color("#334155")
    ax.grid(axis="y", linestyle="--", alpha=0.25, color="#94A3B8")
    ax.legend(facecolor="#1E293B", edgecolor="#334155", labelcolor="#F8FAFC")

    plt.tight_layout()
    fig.savefig(output_path, dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)


def train_and_evaluate(allow_download: bool = True) -> Dict[str, Any]:
    """
    Execute the complete training, evaluation, comparison, and saving pipeline.
    """
    df_clean, dataset_meta = load_and_clean_dataset(allow_download=allow_download)
    X_train, X_test, y_train, y_test = split_dataset(df_clean, test_size=0.2, random_state=42)

    # Fit feature pipeline ONLY on training data to prevent data leakage
    feature_pipeline = build_feature_pipeline(max_features=5000)
    X_train_vec = feature_pipeline.fit_transform(X_train)
    X_test_vec = feature_pipeline.transform(X_test)

    models = {
        "Logistic Regression": LogisticRegression(
            max_iter=1000,
            random_state=42,
            class_weight="balanced",
        ),
        "Multinomial Naive Bayes": MultinomialNB(alpha=0.5),
    }

    evaluation_results: Dict[str, Dict[str, Any]] = {}
    trained_models: Dict[str, Any] = {}

    for name, clf in models.items():
        clf.fit(X_train_vec, y_train)
        trained_models[name] = clf
        evaluation_results[name] = evaluate_model(clf, X_test_vec, y_test)

    # Select best model based on F1-score, then Accuracy
    best_model_name = max(
        evaluation_results.keys(),
        key=lambda m: (
            evaluation_results[m]["f1_score"],
            evaluation_results[m]["accuracy"],
        ),
    )
    best_model = trained_models[best_model_name]
    best_metrics = evaluation_results[best_model_name]

    # Save artifacts
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_model, MODEL_PATH)
    joblib.dump(feature_pipeline.named_transformers["tfidf"], TFIDF_PATH)
    joblib.dump(feature_pipeline, PIPELINE_PATH)

    # Generate visualizations from actual test predictions
    save_confusion_matrix_plot(
        np.array(best_metrics["confusion_matrix"]),
        best_model_name,
        CM_PLOT_PATH,
    )
    save_model_comparison_plot(evaluation_results, COMPARISON_PLOT_PATH)

    summary = {
        "selected_model": best_model_name,
        "train_records": int(len(X_train)),
        "test_records": int(len(X_test)),
        "total_records": int(len(df_clean)),
        "dataset": dataset_meta,
        "models": evaluation_results,
    }

    METRICS_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    results = train_and_evaluate(allow_download=True)
    print(f"Dataset source: {results['dataset']['dataset_source']}")
    print(
        f"Records — Total: {results['total_records']}, "
        f"Train: {results['train_records']}, Test: {results['test_records']}"
    )
    print(f"Selected Model: {results['selected_model']}\n")
    for model_name, m in results["models"].items():
        print(f"=== {model_name} ===")
        print(f"Accuracy : {m['accuracy']:.4f}")
        print(f"Precision: {m['precision']:.4f}")
        print(f"Recall   : {m['recall']:.4f}")
        print(f"F1-Score : {m['f1_score']:.4f}")
        print(m["classification_report_text"])

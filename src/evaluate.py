"""Model evaluation utilities and CLI."""

import argparse
import logging
from pathlib import Path
from typing import Tuple

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)

from train_baseline import prepare_matrices


LOG_FORMAT = "%(asctime)s - %(levelname)s - %(message)s"
logging.basicConfig(level=logging.INFO, format=LOG_FORMAT)


def evaluate_model(model, X_test, y_test, out_dir: Path) -> Tuple[Path, Path]:
    """Generate evaluation figures and return their file paths."""
    out_dir.mkdir(parents=True, exist_ok=True)
    probas = model.predict_proba(X_test)[:, 1]
    preds = (probas >= 0.5).astype(int)

    cm = confusion_matrix(y_test, preds)
    cm_fig_path = out_dir / "confusion_matrix.png"
    fig, ax = plt.subplots(figsize=(4, 4))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm)
    disp.plot(ax=ax, colorbar=False)
    ax.set_title("Confusion Matrix")
    plt.tight_layout()
    plt.savefig(cm_fig_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    fpr, tpr, _ = roc_curve(y_test, probas)
    roc_auc = roc_auc_score(y_test, probas)
    precision, recall, _ = precision_recall_curve(y_test, probas)
    pr_auc = average_precision_score(y_test, probas)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot(fpr, tpr, label=f"ROC AUC = {roc_auc:.3f}")
    axes[0].plot([0, 1], [0, 1], linestyle="--", color="gray")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].set_title("ROC Curve")
    axes[0].legend(loc="lower right")

    axes[1].plot(recall, precision, label=f"PR AUC = {pr_auc:.3f}")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].set_title("Precision-Recall Curve")
    axes[1].legend(loc="upper right")

    plt.tight_layout()
    roc_pr_path = out_dir / "roc_pr_curves.png"
    plt.savefig(roc_pr_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    logging.info("Saved confusion matrix to %s", cm_fig_path)
    logging.info("Saved ROC/PR curves to %s", roc_pr_path)

    return cm_fig_path, roc_pr_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate saved phishing URL model")
    parser.add_argument("--model", default="models/xgb_baseline.joblib", help="Path to trained model")
    parser.add_argument("--vectorizer", default="models/tfidf_url.joblib", help="Path to TF-IDF vectorizer")
    parser.add_argument("--test-csv", default="data/test_split.csv", help="CSV file containing the test split with features")
    parser.add_argument("--fig-dir", default="docs/figures", help="Directory to save evaluation figures")
    args = parser.parse_args()

    model = joblib.load(Path(args.model))
    vectorizer = joblib.load(Path(args.vectorizer))
    test_df = pd.read_csv(Path(args.test_csv))

    X_test, y_test = prepare_matrices(test_df, vectorizer)
    evaluate_model(model, X_test, y_test, Path(args.fig_dir))


if __name__ == "__main__":
    main()

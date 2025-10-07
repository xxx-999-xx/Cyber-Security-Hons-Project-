"""Explainability utilities for phishing URL model."""

import argparse
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.sparse as sp
import xgboost as xgb

from features import url_features
from train_baseline import NUMERIC_FEATURE_COLUMNS, prepare_matrices

try:
    import shap
except ImportError:  # pragma: no cover
    shap = None  # type: ignore


LOG_FORMAT = "%(asctime)s - %(levelname)s - %(message)s"
logging.basicConfig(level=logging.INFO, format=LOG_FORMAT)


def combine_features_single(url: str, vectorizer, numeric_feature_func) -> Tuple[sp.csr_matrix, List[str]]:
    """Create a sparse feature row for a single URL."""
    numeric_feats = numeric_feature_func(url)
    numeric_array = np.array([[numeric_feats[col] for col in NUMERIC_FEATURE_COLUMNS]], dtype=float)
    X_text = vectorizer.transform([url])
    X_numeric = sp.csr_matrix(numeric_array)
    X = sp.hstack([X_text, X_numeric], format="csr")
    text_names = list(vectorizer.get_feature_names_out())
    feature_names = text_names + NUMERIC_FEATURE_COLUMNS
    return X, feature_names


def explain_sample(
    url: str,
    model: xgb.XGBClassifier,
    vectorizer,
    numeric_feature_func=url_features,
    top_k: int = 10,
) -> List[Tuple[str, float]]:
    """Return top contributing features for a single URL prediction."""
    X, feature_names = combine_features_single(url, vectorizer, numeric_feature_func)

    if shap is not None:
        booster = model.get_booster()
        dmatrix = xgb.DMatrix(X, feature_names=feature_names)
        explainer = shap.TreeExplainer(booster)
        shap_values = explainer(dmatrix)
        contributions = shap_values.values[0]
    else:
        importances = model.feature_importances_
        contributions = X.toarray()[0] * importances

    top_indices = np.argsort(np.abs(contributions))[::-1][:top_k]
    return [(feature_names[idx], float(contributions[idx])) for idx in top_indices]


def plot_feature_importances(model: xgb.XGBClassifier, feature_names: List[str], out_path: Path) -> Path:
    importances = model.feature_importances_
    if importances.size != len(feature_names):
        raise ValueError("Feature importance vector size mismatch")
    top_idx = np.argsort(importances)[-25:]
    top_values = importances[top_idx]
    order = np.argsort(top_values)
    top_idx = top_idx[order]
    top_names = [feature_names[i] for i in top_idx]
    top_values = top_values[order]

    fig, ax = plt.subplots(figsize=(6, 8))
    ax.barh(top_names, top_values)
    ax.set_xlabel("Gain")
    ax.set_title("Top Feature Importances (XGBoost)")
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logging.info("Saved feature importance plot to %s", out_path)
    return out_path


def generate_shap_summary(
    model: xgb.XGBClassifier,
    vectorizer,
    df: pd.DataFrame,
    out_path: Path,
    max_samples: int = 200,
) -> Optional[Path]:
    if shap is None:
        logging.warning("SHAP not installed; skipping SHAP summary plot")
        return None

    sample_df = df.sample(min(len(df), max_samples), random_state=42) if len(df) > max_samples else df
    X, _ = prepare_matrices(sample_df, vectorizer)
    feature_names = list(vectorizer.get_feature_names_out()) + NUMERIC_FEATURE_COLUMNS

    booster = model.get_booster()
    dmatrix = xgb.DMatrix(X, feature_names=feature_names)
    explainer = shap.TreeExplainer(booster)
    shap_values = explainer(dmatrix)

    plt.figure(figsize=(10, 6))
    shap.summary_plot(
        shap_values.values,
        features=shap_values.data,
        feature_names=feature_names,
        show=False,
    )
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    logging.info("Saved SHAP summary plot to %s", out_path)
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate explainability artifacts")
    parser.add_argument("--model", default="models/xgb_baseline.joblib", help="Path to trained model")
    parser.add_argument("--vectorizer", default="models/tfidf_url.joblib", help="Path to TF-IDF vectorizer")
    parser.add_argument("--data", default="data/feats_url.csv", help="Feature CSV for sampling")
    parser.add_argument("--out", default="docs/figures/shap_summary.png", help="Output path for SHAP summary plot")
    args = parser.parse_args()

    model = joblib.load(Path(args.model))
    vectorizer = joblib.load(Path(args.vectorizer))
    df = pd.read_csv(Path(args.data))

    shap_path = generate_shap_summary(model, vectorizer, df, Path(args.out))
    if shap_path is None:
        feature_names = list(vectorizer.get_feature_names_out()) + NUMERIC_FEATURE_COLUMNS
        fallback_path = Path(args.out).with_name("feature_importance.png")
        plot_feature_importances(model, feature_names, fallback_path)


if __name__ == "__main__":
    main()

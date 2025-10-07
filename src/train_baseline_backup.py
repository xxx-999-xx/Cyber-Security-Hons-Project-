"""Train baseline XGBoost model for phishing URL detection."""

import argparse
import logging
from pathlib import Path
from typing import Optional, Tuple

import joblib
import numpy as np
import pandas as pd
import scipy.sparse as sp
import xgboost as xgb
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

from tfidf import transform_urls  # type: ignore


LOG_FORMAT = "%(asctime)s - %(levelname)s - %(message)s"
logging.basicConfig(level=logging.INFO, format=LOG_FORMAT)

NUMERIC_FEATURE_COLUMNS = [
    "url_len",
    "host_len",
    "path_len",
    "num_dots",
    "num_hyphen",
    "num_at",
    "num_question",
    "num_digits",
    "num_slash",
    "has_ip",
]


def load_data(feature_path: Path) -> pd.DataFrame:
    df = pd.read_csv(feature_path)
    if "label" not in df.columns:
        raise ValueError("Feature CSV must contain 'label'")
    return df


def prepare_matrices(df: pd.DataFrame, vectorizer) -> Tuple[sp.csr_matrix, np.ndarray]:
    urls = df["url"].astype(str)
    X_text = transform_urls(vectorizer, urls)

    missing_cols = [col for col in NUMERIC_FEATURE_COLUMNS if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing numeric feature columns: {missing_cols}")

    X_numeric = sp.csr_matrix(df[NUMERIC_FEATURE_COLUMNS].astype(float).values)
    X = sp.hstack([X_text, X_numeric], format="csr")
    y = df["label"].astype(int).values
    return X, y


def infer_split_date(date_series: pd.Series) -> pd.Timestamp:
    clean_dates = date_series.dropna()
    if clean_dates.empty:
        raise ValueError("Cannot infer split date from empty date series")
    split_date = clean_dates.quantile(0.8)
    logging.info("Using inferred split date %s", split_date.date())
    return split_date


def time_based_split(
    df: pd.DataFrame, split_date: Optional[pd.Timestamp]
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Timestamp]:
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    if split_date is None:
        split_date = infer_split_date(df["date"])
    train_df = df[(df["date"] < split_date) | df["date"].isna()]
    test_df = df[df["date"] >= split_date]
    if train_df.empty or test_df.empty:
        raise ValueError("Time-based split produced an empty train or test set.")
    logging.info(
        "Time-based split: train=%d, test=%d using split date %s",
        len(train_df),
        len(test_df),
        split_date.date(),
    )
    return train_df, test_df, split_date


def random_split(
    df: pd.DataFrame, test_size: float, random_state: int
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    stratify = df["label"] if df["label"].nunique() > 1 else None
    train_df, test_df = train_test_split(
        df,
        test_size=test_size,
        random_state=random_state,
        stratify=stratify,
    )
    logging.info("Random split: train=%d, test=%d", len(train_df), len(test_df))
    return train_df, test_df


def build_model(random_state: int) -> xgb.XGBClassifier:
    return xgb.XGBClassifier(
        n_estimators=500,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        objective="binary:logistic",
        eval_metric="logloss",
        tree_method="hist",
        reg_lambda=1.0,
        random_state=random_state,
        n_jobs=-1,
    )


def train_model(
    X_train: sp.csr_matrix,
    y_train: np.ndarray,
    X_val: sp.csr_matrix,
    y_val: np.ndarray,
    random_state: int,
) -> xgb.XGBClassifier:
    model = build_model(random_state)
    early_stop = xgb.callback.EarlyStopping(rounds=30, save_best=True)
    model.fit(
        X_train,
        y_train,
        eval_set=[(X_val, y_val)],
        callbacks=[early_stop],
        verbose=False,
    )
    return model


def evaluate(model: xgb.XGBClassifier, X_test: sp.csr_matrix, y_test: np.ndarray) -> None:
    preds = model.predict(X_test)
    probas = model.predict_proba(X_test)[:, 1]
    report = classification_report(y_test, preds, digits=4)
    roc = roc_auc_score(y_test, probas)
    pr = average_precision_score(y_test, probas)
    logging.info("Classification report:\n%s", report)
    logging.info("ROC-AUC: %.4f", roc)
    logging.info("PR-AUC: %.4f", pr)


def save_model(model: xgb.XGBClassifier, output_path: Path) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, output_path)
    logging.info("Saved model to %s", output_path)
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Train baseline XGBoost for phishing URLs")
    parser.add_argument("--features", default="data/feats_url.csv", help="CSV with numeric features")
    parser.add_argument("--vectorizer", default="models/tfidf_url.joblib", help="Path to TF-IDF vectorizer")
    parser.add_argument("--model-out", default="models/xgb_baseline.joblib", help="Output path for trained model")
    parser.add_argument("--test-size", type=float, default=0.2, help="Test size for random split")
    parser.add_argument("--split-date", type=str, default=None, help="Optional split date for time split (YYYY-MM-DD)")
    parser.add_argument("--random-state", type=int, default=42, help="Random seed")
    parser.add_argument("--test-out", default="data/test_split.csv", help="Optional path to persist test split")
    args = parser.parse_args()

    feature_path = Path(args.features)
    vectorizer_path = Path(args.vectorizer)
    model_out = Path(args.model_out)
    test_out = Path(args.test_out) if args.test_out else None

    df = load_data(feature_path)
    vectorizer = joblib.load(vectorizer_path)

    use_time_split = False
    split_date_value: Optional[pd.Timestamp] = None
    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"], errors="coerce")
        if df["date"].notna().any():
            use_time_split = True
            split_date_value = pd.to_datetime(args.split_date) if args.split_date else None

    if use_time_split:
        train_df, test_df, resolved_split_date = time_based_split(df, split_date_value)
        logging.info("Resolved split date: %s", resolved_split_date.date())
    else:
        train_df, test_df = random_split(df, test_size=args.test_size, random_state=args.random_state)

    if len(train_df) < 10:
        raise ValueError("Not enough training samples. Provide more data.")

    if test_out is not None:
        test_out.parent.mkdir(parents=True, exist_ok=True)
        test_df.to_csv(test_out, index=False)
        logging.info("Persisted test split to %s", test_out)

    X_train_full, y_train_full = prepare_matrices(train_df, vectorizer)
    X_test, y_test = prepare_matrices(test_df, vectorizer)

    X_train, X_val, y_train, y_val = train_test_split(
        X_train_full,
        y_train_full,
        test_size=0.2,
        random_state=args.random_state,
        stratify=y_train_full if len(np.unique(y_train_full)) > 1 else None,
    )

    model = train_model(X_train, y_train, X_val, y_val, args.random_state)
    save_model(model, model_out)
    evaluate(model, X_test, y_test)


if __name__ == "__main__":
    main()

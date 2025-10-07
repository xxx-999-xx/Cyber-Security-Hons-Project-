"""TF-IDF utilities for URL character n-grams."""

import argparse
import logging
from pathlib import Path
from typing import Optional

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer


LOG_FORMAT = "%(asctime)s - %(levelname)s - %(message)s"
logging.basicConfig(level=logging.INFO, format=LOG_FORMAT)


def build_vectorizer() -> TfidfVectorizer:
    """Create a TF-IDF vectorizer with predefined hyperparameters."""
    return TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(3, 5),
        max_features=2000,
        lowercase=False,
    )


def fit_vectorizer(urls: pd.Series) -> TfidfVectorizer:
    """Fit the TF-IDF vectorizer on URL strings."""
    vectorizer = build_vectorizer()
    logging.info("Fitting TF-IDF vectorizer on %d URLs", len(urls))
    vectorizer.fit(urls.astype(str))
    return vectorizer


def transform_urls(vectorizer: TfidfVectorizer, urls: pd.Series):
    """Transform URLs to the TF-IDF sparse representation."""
    return vectorizer.transform(urls.astype(str))


def train_and_save_vectorizer(input_path: Path, output_path: Path) -> Path:
    df = pd.read_csv(input_path)
    if "url" not in df.columns:
        raise ValueError("Input CSV must include 'url' column")
    vectorizer = fit_vectorizer(df["url"])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(vectorizer, output_path)
    logging.info("Saved TF-IDF vectorizer to %s", output_path)
    return output_path


def parse_args(args: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fit TF-IDF vectorizer on URLs")
    parser.add_argument("--input", default="data/clean.csv", help="Path to cleaned CSV input")
    parser.add_argument("--output", default="models/tfidf_url.joblib", help="Path to save vectorizer")
    return parser.parse_args(args)


def main() -> None:
    args = parse_args()
    train_and_save_vectorizer(Path(args.input), Path(args.output))


if __name__ == "__main__":
    main()

"""Data preparation utilities for phishing URL dataset."""

import argparse
import logging
from pathlib import Path
from typing import Optional

import pandas as pd
from urllib.parse import urlparse


LOG_FORMAT = "%(asctime)s - %(levelname)s - %(message)s"
logging.basicConfig(level=logging.INFO, format=LOG_FORMAT)


def is_valid_url(url: str) -> bool:
    """Return True if the URL string is well-formed and has a network location."""
    if not isinstance(url, str) or not url:
        return False
    parsed = urlparse(url.strip())
    if parsed.scheme not in {"http", "https"}:
        return False
    if not parsed.netloc:
        return False
    return True


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Drop duplicate rows and rows with invalid URLs."""
    initial_rows = len(df)
    df = df.drop_duplicates()
    logging.info("Dropped %d duplicate rows", initial_rows - len(df))

    mask_valid = df["url"].apply(is_valid_url)
    invalid_count = (~mask_valid).sum()
    if invalid_count:
        logging.info("Dropping %d rows with invalid URLs", invalid_count)
    df = df.loc[mask_valid].copy()
    df["url"] = df["url"].str.strip()
    return df


def prepare_data(input_path: Path, output_path: Path) -> Path:
    """Read raw CSV, clean it, and write cleaned CSV."""
    logging.info("Reading raw data from %s", input_path)
    df = pd.read_csv(input_path)
    if "url" not in df.columns or "label" not in df.columns:
        raise ValueError("Input CSV must contain 'url' and 'label' columns")

    df = clean_data(df)
    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"], errors="coerce")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    logging.info("Wrote cleaned data with %d rows to %s", len(df), output_path)
    return output_path


def parse_args(args: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Clean phishing URL dataset")
    parser.add_argument("--input", default="data/raw.csv", help="Path to raw CSV input")
    parser.add_argument("--output", default="data/clean.csv", help="Path to save cleaned CSV")
    return parser.parse_args(args)


def main() -> None:
    args = parse_args()
    prepare_data(Path(args.input), Path(args.output))


if __name__ == "__main__":
    main()

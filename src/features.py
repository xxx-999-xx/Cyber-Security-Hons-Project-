"""Feature extraction for phishing URL detection."""

import argparse
import logging
import re
from pathlib import Path
from typing import Dict, Optional

import pandas as pd
from urllib.parse import urlparse


LOG_FORMAT = "%(asctime)s - %(levelname)s - %(message)s"
logging.basicConfig(level=logging.INFO, format=LOG_FORMAT)

IPV4_REGEX = re.compile(r"^(?:\d{1,3}\.){3}\d{1,3}$")


def url_features(url: str) -> Dict[str, float]:
    """Compute handcrafted numeric features for a URL."""
    parsed = urlparse(url)
    host = parsed.netloc or ""
    path = parsed.path or ""

    features = {
        "url_len": float(len(url)),
        "host_len": float(len(host)),
        "path_len": float(len(path)),
        "num_dots": float(url.count(".")),
        "num_hyphen": float(url.count("-")),
        "num_at": float(url.count("@")),
        "num_question": float(url.count("?")),
        "num_digits": float(sum(ch.isdigit() for ch in url)),
        "num_slash": float(url.count("/")),
        "has_ip": float(1 if IPV4_REGEX.match(host.split(":")[0]) else 0),
    }
    return features


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Apply URL feature extraction to the dataframe."""
    feature_records = df["url"].apply(url_features).apply(pd.Series)
    combined = pd.concat([df.reset_index(drop=True), feature_records], axis=1)
    return combined


def generate_features(input_path: Path, output_path: Path) -> Path:
    logging.info("Reading cleaned data from %s", input_path)
    df = pd.read_csv(input_path)
    if "url" not in df.columns:
        raise ValueError("Input CSV must include 'url' column")

    df_feats = add_features(df)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df_feats.to_csv(output_path, index=False)
    logging.info("Wrote features to %s", output_path)
    return output_path


def parse_args(args: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate URL features")
    parser.add_argument("--input", default="data/clean.csv", help="Path to cleaned CSV input")
    parser.add_argument("--output", default="data/feats_url.csv", help="Path to save feature CSV")
    return parser.parse_args(args)


def main() -> None:
    args = parse_args()
    generate_features(Path(args.input), Path(args.output))


if __name__ == "__main__":
    main()

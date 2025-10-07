# Phishing Website Detection Baseline

This repository provides a reproducible baseline pipeline for phishing website detection. It includes modular Python scripts and a companion Jupyter notebook that transform raw URL data into engineered features, train an XGBoost classifier, evaluate performance, and produce explainability artifacts.

## Prerequisites

- Python 3.8 or newer
- Recommended: create and activate a virtual environment

Install the required libraries:

`
pip install pandas scikit-learn xgboost joblib matplotlib shap scipy
`

> **Note:** shap is optional. If it is not available, the explainability script falls back to an XGBoost feature-importance plot.

## Data layout

Place the raw dataset at data/raw.csv with columns url, label (0 benign, 1 phish), and optionally date (YYYY-MM-DD). The pipeline will create the remaining artifacts under data/, models/, and docs/figures/.

## Pipeline scripts

Each stage can be executed end-to-end or individually:

1. **Clean raw data**
   `ash
   python src/prepare_data.py --input data/raw.csv --output data/clean.csv
   `
2. **Generate URL heuristics**
   `ash
   python src/features.py --input data/clean.csv --output data/feats_url.csv
   `
3. **Fit TF-IDF vectorizer**
   `ash
   python src/tfidf.py --input data/clean.csv --output models/tfidf_url.joblib
   `
4. **Train baseline XGBoost model**
   `ash
   python src/train_baseline.py --features data/feats_url.csv --vectorizer models/tfidf_url.joblib --model-out models/xgb_baseline.joblib
   `
   - If the dataset has a date column, the script performs a time-based split (train < split date, test ≥ split date). Override the split point with --split-date YYYY-MM-DD.
   - Without dates, the script performs a stratified random split. The resolved test split is saved to data/test_split.csv for downstream evaluation.
5. **Evaluate and produce figures**
   `ash
   python src/evaluate.py --model models/xgb_baseline.joblib --vectorizer models/tfidf_url.joblib --test-csv data/test_split.csv --fig-dir docs/figures
   `
   This generates docs/figures/confusion_matrix.png and docs/figures/roc_pr_curves.png.
6. **Explainability artifacts**
   `ash
   python src/explainability.py --model models/xgb_baseline.joblib --vectorizer models/tfidf_url.joblib --data data/feats_url.csv --out docs/figures/shap_summary.png
   `
   If SHAP is unavailable, the script writes docs/figures/feature_importance.png instead.

## Notebook workflow

Execute the full pipeline (including both time-based and random splits) by running:

`
jupyter nbconvert --to notebook --execute notebooks/baseline_url.ipynb
`

The notebook mirrors the CLI steps, logs metrics, compares split strategies, and saves all required artifacts. It concludes with a summary and suggested extensions.

## Outputs

- data/feats_url.csv: engineered features
- models/tfidf_url.joblib: TF-IDF vectorizer
- models/xgb_baseline.joblib: time-split baseline model
- docs/figures/confusion_matrix.png & docs/figures/roc_pr_curves.png: evaluation plots
- docs/figures/shap_summary.png (or feature_importance.png): explainability plot
- notebooks/baseline_url.ipynb: reproducible pipeline notebook

## Minimal web detector

Run a lightweight Flask app that accepts URLs and reports phishing probabilities:

`
pip install flask
python src/webapp.py
`

Open `http://127.0.0.1:5000/` in a browser, paste one URL per line, and submit to view the predicted label and probability. The app reuses the trained model (`models/xgb_baseline.joblib`) and TF-IDF vectorizer (`models/tfidf_url.joblib`), so generate those artifacts before launching.

## Troubleshooting

- Ensure data/raw.csv is present before launching the notebook or scripts.
- When running on Windows PowerShell, prefix commands with python instead of python3.
- If GPU acceleration is available, adjust 	ree_method or other XGBoost parameters in src/train_baseline.py as needed.

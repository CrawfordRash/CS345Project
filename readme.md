# Sentiment Classification of Amazon Health and Personal Care Reviews (CS345)

Data-preparation phase: download, explore, clean, label, deduplicate, take a stratified
50,000-review sample and split it 80/20 into `train.csv` (40,000) / `test.csv` (10,000),
ready for TF-IDF + LinearSVC. This repo part does **no** vectorisation or model training.

## Dataset
Amazon Reviews 2023, category Health_and_Personal_Care (McAuley Lab, UCSD).
- URL: https://mcauleylab.ucsd.edu/public_datasets/data/amazon_2023/raw/review_categories/Health_and_Personal_Care.jsonl.gz
- Size: 69,510,493 bytes (494,121 reviews)
- SHA256: `e2aa4fb0231318feb64e75dab905463414f14b7b4f3c547881782c000e36612c`

## Environment (Python 3.11)
Windows PowerShell:
```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
```
macOS / Linux:
```bash
python3.11 -m venv .venv
source .venv/bin/activate
```
Install dependencies (pandas, numpy, scikit-learn, pytest, exact versions pinned):
```
pip install -r requirements.txt
```

## Obtain the dataset
Windows PowerShell (use `curl.exe`, not the `curl` alias):
```powershell
New-Item -ItemType Directory -Force data\raw | Out-Null
curl.exe -L --fail -o data/raw/Health_and_Personal_Care.jsonl.gz https://mcauleylab.ucsd.edu/public_datasets/data/amazon_2023/raw/review_categories/Health_and_Personal_Care.jsonl.gz
```
macOS / Linux:
```bash
mkdir -p data/raw
curl -L --fail -o data/raw/Health_and_Personal_Care.jsonl.gz https://mcauleylab.ucsd.edu/public_datasets/data/amazon_2023/raw/review_categories/Health_and_Personal_Care.jsonl.gz
```

## Run
```
python src/explore.py       # -> results/exploration_summary.{json,md}
python src/preprocess.py    # -> data/processed/*.csv, results/preprocessing_summary.json, results/split_manifest.json
python src/verify_split.py  # compares SHA256 of raw + processed files with the manifest
python src/train_model.py   # TF-IDF + LinearSVC grid search (about 4 min), single test evaluation
python src/error_analysis.py  # misclassified-review analysis -> results/error_*.{json,md,png}, misclassified_reviews.csv
pytest -v                   # unit tests + checks on the generated files and model outputs
```

## Outputs and schemas
| File | Columns | Purpose |
|---|---|---|
| `data/processed/train.csv` | `source_row,text,label` (40,000 rows) | model training |
| `data/processed/test.csv` | `source_row,text,label` (10,000 rows) | final evaluation only |
| `data/processed/split_metadata.csv` | `source_row,split,rating,title_raw,text_raw` (50,000 rows) | **error analysis only** |
| `results/exploration_summary.{json,md}` | | raw-data statistics |
| `results/preprocessing_summary.json` | | step counts, class tables, leakage investigation, runtime |
| `results/split_manifest.json` | | dataset/code/output hashes, seed, versions |

`text` = cleaned (title + " " + review text): HTML entities unescaped, tags and URLs removed,
lowercased, whitespace collapsed. Stopwords, punctuation, numbers and negations are kept.

Titles that consist only of a star rating (Amazon's auto-generated "Five Stars" / "One Star", or a
typed "5 stars!") are left out of `text`, because they state the rating, which would leak the label
into the predictor. The review body is kept, and the original title stays in `split_metadata.csv`.
This affects 60,447 eligible reviews (6,742 of the 50,000 sampled). It changes only the text, not
which reviews are sampled or how they are split.

Labels: `0` = negative (rating 1-2), `1` = positive (rating 4-5). Rating 3 (neutral) is excluded.

## Loading example
```python
import pandas as pd
# keep_default_na=False so a review that is literally "NA" or "null" is not read as missing
train = pd.read_csv("data/processed/train.csv", keep_default_na=False)
test = pd.read_csv("data/processed/test.csv", keep_default_na=False)

X_train, y_train = train["text"], train["label"]
X_test, y_test = test["text"], test["label"]
```
**`source_row` is an identifier only (line number in the raw file). It must never be used as a
predictor.** The only predictor column is `text`.

## Why a 50k subsample?
After cleaning there are about 452k eligible reviews. Repeated 5-fold cross-validation and grid
searches over TF-IDF + LinearSVC settings on 400k+ reviews are too slow and memory-heavy on our
laptops. A stratified 50,000-review sample keeps the class ratio (about 21.53% negative / 78.47% positive).
No class balancing is applied.

## Reproducibility
- Seed: `42` (`RANDOM_SEED` in `src/preprocess.py`), used for both the sample and the split.
- Re-running `preprocess.py` on the same raw file with the same package versions gives byte-identical
  CSVs. CSVs are written with UTF-8 and `\n` line endings so hashes match across operating systems.
- `python src/verify_split.py` prints MATCH/MISMATCH for the raw file and each CSV against
  `results/split_manifest.json` and exits non-zero on any mismatch.

## Rules for modelling
- Keep the test set untouched: no tuning, feature selection or model selection on it. Evaluate once at the end.
- Fit the vectorizer only inside a scikit-learn `Pipeline` on the training folds (cross-validation on
  `train.csv` only), never on the full data or on the test set.
- `split_metadata.csv` is for error analysis only. Never merge it into model inputs.

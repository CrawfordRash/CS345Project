# Sentiment Classification of Amazon Health and Personal Care Reviews (CS345)

Binary sentiment classification (negative = 1-2 stars, positive = 4-5 stars) of Amazon reviews:
- **Data preparation:** download, explore, clean, label, deduplicate, take a stratified 50,000-review
  sample and split it 80/20 into `train.csv` (40,000) / `test.csv` (10,000).
- **Model:** a vectorizer (TF-IDF or word counts) + LinearSVC, tuned by grid search with 5-fold CV on
  `train.csv`, compared with three baselines, and evaluated once on `test.csv` (see [Model](#model)).
- **Error analysis** of the tuned model's test-set mistakes.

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
python src/train_model.py   # baselines + 288-config grid search (about 35 min on 22 cores), then one test evaluation
python src/error_analysis.py  # misclassified-review analysis of the tuned model -> results/error_*.{json,md,png}, misclassified_reviews.csv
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
| `results/hypothesis.md` | | hypothesis, written by hand **before** training |
| `results/best_params.json` | | best grid parameters, CV scores, grid definition, runtimes |
| `results/cv_results.csv` | one row per grid configuration (288) | CV mean/SD, rank, fit time |
| `results/model_comparison.{csv,md}` | `model,cv_macro_f1_mean,cv_macro_f1_std,test_accuracy,test_macro_f1,test_negative_f1` | four-model table; the `.md` adds the hypothesis outcome and every classification report |
| `results/hypothesis_result.json` | | observed tuned-vs-untuned test gain and whether the hypothesis held |
| `results/test_metrics.json` | | tuned model's test metrics, confusion matrix, classification report |
| `results/test_predictions.csv` | `source_row,label,predicted_label,decision_score` (10,000 rows) | tuned model's test predictions, read by `error_analysis.py` |
| `results/top_coefficients.csv` | `direction,rank,feature,coefficient,n_words` | strongest features of the tuned model |
| `results/confusion_matrix.png`, `results/cv_f1_vs_C.png` | | plots |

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

## Model
`src/train_model.py` uses only `train.csv` until a model has been chosen, then evaluates on `test.csv` once.

**Grid search.** `GridSearchCV` over `Pipeline(vect, LinearSVC(random_state=42))`, with
`StratifiedKFold(5, shuffle=True, random_state=42)` and `scoring="f1_macro"`. The vectorizer is refit
inside every training fold. The grid is a list of two grids, because `sublinear_tf` exists only for
TF-IDF. That gives 192 TF-IDF configurations + 96 CountVectorizer configurations = 288.

| Parameter | Values |
|---|---|
| `vect` | `TfidfVectorizer()`, `CountVectorizer()` |
| `ngram_range` | (1, 1), (1, 2) |
| `min_df` | 1, 2 |
| `max_df` | 1.0, 0.9 |
| `stop_words` | None, "english" (None is kept because the English list removes "not", "no", "never") |
| `sublinear_tf` (TF-IDF only) | True, False |
| `C` | 0.1, 1, 10 |
| `class_weight` | None, "balanced" |

**Baselines.** Each is scored on the same CV folds with macro F1, then refit on all of `train.csv`
and evaluated on the test set alongside the tuned model:
majority class (`DummyClassifier(strategy="most_frequent")`), `TfidfVectorizer()` + `LogisticRegression(max_iter=1000)`,
and the untuned `TfidfVectorizer()` + `LinearSVC(random_state=42)`.

**Hypothesis.** Written in `results/hypothesis.md` before the run: tuning improves test macro F1 by
about 2–3 points over the untuned LinearSVC. The script checks it and writes `results/hypothesis_result.json`.

### Results
Best parameters: `TfidfVectorizer(ngram_range=(1, 2), min_df=1, max_df=1.0, stop_words=None, sublinear_tf=False)`
+ `LinearSVC(C=1, class_weight="balanced")`. This is the same model as with the earlier 96-configuration grid,
so the test predictions and the error analysis are unchanged.

| Model | CV macro F1 (mean ± SD) | Test accuracy | Test macro F1 | Test negative-class F1 |
|---|---:|---:|---:|---:|
| Majority class | 0.4397 ± 0.0000 | 0.7847 | 0.4397 | 0.0000 |
| TF-IDF + LogisticRegression | 0.8853 ± 0.0043 | 0.9270 | 0.8851 | 0.8157 |
| TF-IDF + LinearSVC, untuned | 0.8956 ± 0.0041 | 0.9305 | 0.8947 | 0.8333 |
| **Tuned LinearSVC** | **0.9214 ± 0.0036** | **0.9477** | **0.9231** | **0.8796** |

- **Hypothesis held:** tuning raised test macro F1 by 2.84 points (0.8947 → 0.9231). In CV the gain was 2.59 points.
  Most of the gain is on the minority negative class (F1 0.8333 → 0.8796).
- **What mattered:** bigrams (best CV 0.9214 vs 0.8963 for unigrams only), `class_weight="balanced"`
  (0.9214 vs 0.9165) and C = 1. English stop-word removal hurt (best 0.8874 vs 0.9214), as expected,
  because it removes negations. TF-IDF beat raw counts (0.9214 vs 0.9119).
- **What did not matter:** `max_df = 0.9` gave exactly the same CV score as 1.0 for all 144 pairs. The most
  common term ("the") appears in only 51% of training reviews, so nothing reaches the 90% cut-off.
  `sublinear_tf` changed the best score by less than 0.0001.
- LinearSVC logged 290 convergence warnings (1,000-iteration limit) over the 1,440 CV fits. Fits with
  C = 10 and with CountVectorizer were the slowest. The final model converged in 82 iterations.

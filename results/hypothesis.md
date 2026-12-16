# Hypothesis (written 2026-12-15, before running the updated `src/train_model.py`)

**Hypothesis:** tuning will improve **test** macro F1 by about **2–3 points** over the untuned LinearSVC
(`TfidfVectorizer()` + `LinearSVC(random_state=42)`, all other parameters default).

**Why this range:** with the previous 96-configuration grid, the tuned model beat the untuned one by
2.59 points of macro F1 in 5-fold cross-validation on `train.csv` (0.9214 vs 0.8956). The expanded grid
adds CountVectorizer, English stop-word removal and `max_df`, but it also drops some values used before
(`min_df = 5`, `C = 0.01`), so we expect a gain of about the same size, and a similar gain on the test set.

**How it is checked:** `src/train_model.py` computes
gain = (tuned test macro F1 − untuned test macro F1) × 100 and writes it to `results/hypothesis_result.json`.

- **Held:** 2.0 ≤ gain ≤ 3.0 points.
- **Not held:** any other gain. The result file says whether tuning still helped (gain > 0) but by less or
  more than predicted, or did not help at all.

The test set is used once, at the end, only to report this and the other final metrics. Nothing is chosen from it.

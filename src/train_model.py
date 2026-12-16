"""Phase 2: TF-IDF / Count + LinearSVC sentiment model, compared with three baselines.

Usage (from the workspace root):  python src/train_model.py

Steps
  1. Load train.csv (keep_default_na=False). The only predictor is `text`.
  2. Baselines, scored with the same 5 stratified CV folds and macro F1 as the grid search:
     majority class, LogisticRegression on default TF-IDF, untuned TF-IDF + LinearSVC.
  3. GridSearchCV over Pipeline(vectorizer, LinearSVC) on train.csv only. The vectorizer
     (TfidfVectorizer or CountVectorizer) is itself a grid parameter and is refit inside every training fold.
  4. Refit each baseline on all of train.csv (GridSearchCV refits the tuned model).
  5. Load test.csv and evaluate all four models on it, once, at the very end. Nothing is chosen from it.
  6. Save metrics, the model comparison, classification reports, the hypothesis check, plots,
     top coefficients and per-review test predictions (tuned model) to results/.

The hypothesis was written to results/hypothesis.md before the run; this script only checks it.
"""
import json
import os
import textwrap
import time
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # write PNG files without needing a display
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from sklearn.base import BaseEstimator
from sklearn.dummy import DummyClassifier
from sklearn.exceptions import UndefinedMetricWarning
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix, f1_score,
                             precision_recall_fscore_support)
from sklearn.model_selection import GridSearchCV, ParameterGrid, StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

# GridSearchCV's worker processes inherit this. Without it they buffer their verbose=2 "[CV] END" lines
# when output goes to a file or pipe, so a log shows grid-search progress only in large bursts.
os.environ.setdefault("PYTHONUNBUFFERED", "1")

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
RES = ROOT / "results"
SEED = 42
CLASS_NAMES = ["negative", "positive"]  # label 0, label 1

# Parameters shared by both vectorizers. Grid size: 2 * 2 * 2 * 2 * 3 * 2 = 96 per vectorizer setting.
_SHARED_GRID = {
    "vect__ngram_range": [(1, 1), (1, 2)],
    "vect__min_df": [1, 2],
    "vect__max_df": [1.0, 0.9],
    # None must stay in the grid: sklearn's English stop list removes negations ("not", "no", "never").
    "vect__stop_words": [None, "english"],
    "svc__C": [0.1, 1, 10],
    "svc__class_weight": [None, "balanced"],
}
# A list of grids, because sublinear_tf exists only for TF-IDF: 96 * 2 (TF-IDF) + 96 (Count) = 288 configs.
PARAM_GRID = [
    {"vect": [TfidfVectorizer()], "vect__sublinear_tf": [True, False], **_SHARED_GRID},
    {"vect": [CountVectorizer()], **_SHARED_GRID},
]
PARAM_NAMES = ["vect", "vect__ngram_range", "vect__min_df", "vect__max_df", "vect__stop_words",
               "vect__sublinear_tf", "svc__C", "svc__class_weight"]
NOT_APPLICABLE = "n/a"  # e.g. sublinear_tf for CountVectorizer rows

# The four models in the comparison, in table order.
MODEL_LABELS = {
    "majority_class": "Majority class: DummyClassifier(strategy='most_frequent')",
    "logistic_regression": "TfidfVectorizer() + LogisticRegression(max_iter=1000)",
    "untuned_linear_svc": "TfidfVectorizer() + LinearSVC(random_state=42), defaults",
    "tuned_linear_svc": "Tuned vectorizer + LinearSVC (GridSearchCV best, refit on train.csv)",
}

# Pre-registered in results/hypothesis.md: tuned minus untuned LinearSVC test macro F1, in points.
HYPOTHESIS = {
    "text": "Tuning will improve test macro F1 by about 2-3 points over the untuned LinearSVC.",
    "source": "results/hypothesis.md",
    "min_gain_points": 2.0,
    "max_gain_points": 3.0,
}

# Tokens that mark negation. The default token pattern keeps only tokens of 2+ word characters,
# so "don't" becomes "don" (the "t" is dropped) and "didn't" becomes "didn".
NEGATION_TOKENS = {"not", "no", "never", "nothing", "don", "didn", "doesn", "isn", "wasn",
                   "won", "wouldn", "couldn", "shouldn", "aren", "weren", "can", "cannot"}

# Chart colors (reference dataviz palette): blue/orange categorical slots, blue sequential ramp.
INK, INK_2 = "#191919", "#666666"
BLUE, ORANGE = "#257de0", "#f47230"
BLUE_RAMP = LinearSegmentedColormap.from_list(
    "blue_ramp", ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#2370cd", "#0f4a96", "#0e3d7e"])


# ----------------------------------------------------------------- models
def build_pipeline(vectorizer=None):
    """Vectorizer inside the Pipeline, so it is fit only on the data passed to .fit (the training folds)."""
    return Pipeline([
        ("vect", vectorizer if vectorizer is not None else TfidfVectorizer()),
        ("svc", LinearSVC(random_state=SEED)),
    ])


def build_baselines():
    """The three untuned models, in table order. The tuned model comes from the grid search."""
    return {
        "majority_class": DummyClassifier(strategy="most_frequent"),
        "logistic_regression": Pipeline([("vect", TfidfVectorizer()),
                                         ("clf", LogisticRegression(max_iter=1000))]),
        "untuned_linear_svc": build_pipeline(),
    }


def make_cv():
    return StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)


def cv_macro_f1(model, X, y):
    """Macro F1 on the shared CV folds (same folds as the grid search: fixed seed, same data)."""
    with warnings.catch_warnings():
        # The majority baseline never predicts class 0, so its class-0 precision is undefined (scored 0).
        warnings.simplefilter("ignore", UndefinedMetricWarning)
        n_jobs = 1 if isinstance(model, DummyClassifier) else -1  # in-process, so the filter applies
        return cross_val_score(model, X, y, cv=make_cv(), scoring="f1_macro", n_jobs=n_jobs)


# ----------------------------------------------------------------- helpers
def load(name):
    df = pd.read_csv(PROC / name, keep_default_na=False)
    assert list(df.columns) == ["source_row", "text", "label"], df.columns
    return df


def r4(x):
    return round(float(x), 4)


def param_str(v):
    """Grid value as written to CSV/JSON: estimators by class name, tuples and None as strings."""
    if isinstance(v, BaseEstimator):
        return type(v).__name__
    if v is None:
        return "None"
    if isinstance(v, tuple):
        return str(v)
    return v


def json_value(v):
    """Grid value for JSON: tuples as lists, estimators by class name, None as null."""
    if v is None or isinstance(v, (bool, int, float, str)):
        return v
    return list(v) if isinstance(v, tuple) else param_str(v)


def json_params(params):
    return {k: json_value(v) for k, v in params.items()}


def trim_cv_results(cv_results):
    # Parameters come from cv_results["params"], so a value that does not apply to a row
    # (sublinear_tf for CountVectorizer) is "n/a" rather than being confused with None.
    rows = [{p: param_str(params[p]) if p in params else NOT_APPLICABLE for p in PARAM_NAMES}
            for params in cv_results["params"]]
    df = pd.DataFrame(rows)
    for c in ["mean_test_score", "std_test_score", "rank_test_score", "mean_train_score",
              "std_train_score", "mean_fit_time", "mean_score_time"]:
        df[c] = cv_results[c]
    return df.sort_values(["rank_test_score", "mean_test_score"], ascending=[True, False], kind="mergesort")


def compute_metrics(y_true, y_pred):
    acc = accuracy_score(y_true, y_pred)
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=[0, 1], zero_division=0)
    out = {"accuracy": r4(acc), "per_class": {}}
    for i, name in enumerate(CLASS_NAMES):
        out["per_class"][f"{i}_{name}"] = {
            "precision": r4(p[i]), "recall": r4(r[i]), "f1": r4(f[i]), "support": int(s[i])}
    for avg in ("macro", "weighted"):
        pa, ra, fa, _ = precision_recall_fscore_support(y_true, y_pred, average=avg, zero_division=0)
        out[f"{avg}_avg"] = {"precision": r4(pa), "recall": r4(ra), "f1": r4(fa)}
    return out


def report_text(y_true, y_pred):
    return classification_report(y_true, y_pred, labels=[0, 1], zero_division=0,
                                 target_names=["negative (0)", "positive (1)"], digits=4)


def check_hypothesis(untuned_f1, tuned_f1, lo=HYPOTHESIS["min_gain_points"], hi=HYPOTHESIS["max_gain_points"]):
    """Compare the observed test macro F1 gain (in points) with the pre-registered range [lo, hi]."""
    gain = round((tuned_f1 - untuned_f1) * 100, 2)
    held = lo <= gain <= hi
    if held:
        verdict = f"Held: tuning improved test macro F1 by {gain:.2f} points (predicted {lo:g}-{hi:g})."
    elif gain > hi:
        verdict = f"Not held: tuning improved test macro F1 by {gain:.2f} points, more than the predicted {lo:g}-{hi:g}."
    elif gain > 0:
        verdict = f"Not held: tuning improved test macro F1 by only {gain:.2f} points, less than the predicted {lo:g}-{hi:g}."
    else:
        verdict = f"Not held: tuning did not improve test macro F1 (change {gain:+.2f} points; predicted +{lo:g} to +{hi:g})."
    return {"observed_gain_points": gain, "held": bool(held), "verdict": verdict}


# ----------------------------------------------------------------- plots
def plot_confusion_matrix(cm, path):
    cm_norm = cm / cm.sum(axis=1, keepdims=True)
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    panels = [(cm, "Counts", lambda v: f"{v:,}"), (cm_norm, "Normalized by true class", lambda v: f"{v:.4f}")]
    for ax, (mat, title, fmt) in zip(axes, panels):
        scaled = mat / mat.max()
        ax.imshow(scaled, cmap=BLUE_RAMP, vmin=0, vmax=1)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, fmt(mat[i, j]), ha="center", va="center", fontsize=13,
                        color="white" if scaled[i, j] > 0.55 else INK)
        ax.set_title(title, fontsize=11, color=INK)
        ax.set_xticks([0, 1], [f"{n} ({k})" for k, n in enumerate(CLASS_NAMES)])
        ax.set_yticks([0, 1], [f"{n} ({k})" for k, n in enumerate(CLASS_NAMES)])
        ax.set_xlabel("Predicted label", color=INK_2)
        ax.set_ylabel("True label", color=INK_2)
        ax.tick_params(colors=INK_2, length=0)
        for s in ax.spines.values():
            s.set_visible(False)
    fig.suptitle(f"Tuned model: confusion matrix on test set (n = {cm.sum():,})", fontsize=12, color=INK)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_f1_vs_c(cv_df, best_params, path):
    """CV macro F1 against C with every other parameter fixed at its best value."""
    mask = np.ones(len(cv_df), dtype=bool)
    fixed = []
    for p in PARAM_NAMES:
        if p == "svc__C":
            continue
        best = param_str(best_params[p]) if p in best_params else NOT_APPLICABLE
        mask &= cv_df[p].astype(str).values == str(best)
        if best != NOT_APPLICABLE:
            fixed.append(f"{p.split('__')[-1]}={best}")
    sub = cv_df[mask].sort_values("svc__C")
    c = sub["svc__C"].astype(float).values

    fig, ax = plt.subplots(figsize=(7, 4.8))
    ax.fill_between(c, sub["mean_test_score"] - sub["std_test_score"],
                    sub["mean_test_score"] + sub["std_test_score"], color=BLUE, alpha=0.15, lw=0)
    ax.plot(c, sub["mean_test_score"], color=BLUE, lw=2, marker="o", ms=7,
            label="CV validation (mean ± 1 SD over 5 folds)")
    ax.plot(c, sub["mean_train_score"], color=ORANGE, lw=2, marker="s", ms=7, ls="--",
            label="CV training folds (mean)")
    best_c = float(best_params["svc__C"])
    best_row = sub[sub["svc__C"].astype(float) == best_c].iloc[0]
    ax.annotate(f"best C = {best_params['svc__C']}\nF1 = {best_row['mean_test_score']:.4f}",
                xy=(best_c, best_row["mean_test_score"]), xytext=(0, -38), textcoords="offset points",
                ha="center", fontsize=9, color=INK,
                arrowprops=dict(arrowstyle="-", color=INK_2, lw=1))
    ax.set_xscale("log")
    ax.set_xticks(c, [f"{v:g}" for v in c])
    ax.set_xlabel("LinearSVC C (log scale)", color=INK_2)
    ax.set_ylabel("Macro F1", color=INK_2)
    ax.set_title("Macro F1 vs C (5-fold CV on train.csv)", fontsize=12, color=INK, loc="left", pad=30)
    ax.text(0, 1.02, textwrap.fill("Fixed: " + ", ".join(fixed), 105), transform=ax.transAxes,
            fontsize=8, color=INK_2)
    ax.grid(axis="y", color="#e6e6e6", lw=0.8)
    ax.tick_params(colors=INK_2)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ----------------------------------------------------------------- coefficients
def top_coefficients(model, k=20):
    names = model.named_steps["vect"].get_feature_names_out()
    coef = model.named_steps["svc"].coef_.ravel()  # > 0 pushes towards label 1 (positive)
    order = np.argsort(coef)
    rows = []
    for direction, idx in (("positive", order[::-1][:k]), ("negative", order[:k])):
        for rank, i in enumerate(idx, start=1):
            rows.append({"direction": direction, "rank": rank, "feature": names[i],
                         "coefficient": r4(coef[i]), "n_words": len(names[i].split())})
    return pd.DataFrame(rows), names, coef


def negation_ngrams(names, coef, k=20):
    """Multi-word features that contain a negation token, by most negative / positive weight."""
    is_neg = np.array([len(n.split()) > 1 and bool(NEGATION_TOKENS & set(n.split())) for n in names])
    idx = np.where(is_neg)[0]
    ranks = np.empty(len(coef), dtype=int)  # rank 1 = most negative coefficient overall
    ranks[np.argsort(coef)] = np.arange(1, len(coef) + 1)
    by_coef = idx[np.argsort(coef[idx])]
    return [(names[i], coef[i], ranks[i]) for i in by_coef[:k]], \
           [(names[i], coef[i], len(coef) + 1 - ranks[i]) for i in by_coef[::-1][:k]], int(is_neg.sum())


# ----------------------------------------------------------------- comparison outputs
def write_comparison(rows, reports, hyp, path_csv, path_md):
    table = pd.DataFrame(rows)
    table.to_csv(path_csv, index=False, lineterminator="\n")
    md = ["# Model comparison", "",
          "CV = the same 5 stratified folds of `train.csv` for every model (macro F1, mean ± SD). "
          "Test = `test.csv` (10,000 reviews), used once at the end after the tuned model was chosen by CV.", "",
          "| Model | CV macro F1 | Test accuracy | Test macro F1 | Test negative-class F1 |",
          "|---|---:|---:|---:|---:|"]
    for r in rows:
        md.append(f"| {MODEL_LABELS[r['model']]} | {r['cv_macro_f1_mean']:.4f} ± {r['cv_macro_f1_std']:.4f} | "
                  f"{r['test_accuracy']:.4f} | {r['test_macro_f1']:.4f} | {r['test_negative_f1']:.4f} |")
    md += ["", "## Hypothesis", "",
           f"Pre-registered in `{HYPOTHESIS['source']}`: {HYPOTHESIS['text']}", "",
           f"- Untuned LinearSVC test macro F1: {hyp['untuned_test_macro_f1']:.4f}",
           f"- Tuned LinearSVC test macro F1: {hyp['tuned_test_macro_f1']:.4f}",
           f"- Gain on test: {hyp['observed_gain_points']:.2f} points (in CV: {hyp['cv_gain_points']:.2f} points)",
           f"- **{hyp['verdict']}**", "",
           "## Classification reports (test set)", ""]
    for key, rep in reports.items():
        md += [f"### {MODEL_LABELS[key]}", "", "```", rep.rstrip(), "```", ""]
    path_md.write_text("\n".join(md), encoding="utf-8", newline="\n")
    return table


# ----------------------------------------------------------------- main
def main():
    t_start = time.perf_counter()
    RES.mkdir(exist_ok=True)
    if not (ROOT / HYPOTHESIS["source"]).exists():
        raise SystemExit(f"Write the hypothesis to {HYPOTHESIS['source']} before training.")
    train = load("train.csv")
    X_train, y_train = train["text"], train["label"]
    print(f"train: {len(train):,} rows, negatives = {(y_train == 0).sum():,}")

    # 1. Baselines: same CV folds and metric as the grid search (train.csv only).
    baselines = build_baselines()
    cv_scores = {}
    t0 = time.perf_counter()
    for key, model in baselines.items():
        cv_scores[key] = cv_macro_f1(model, X_train, y_train)
        print(f"{key:20s} CV macro F1 = {cv_scores[key].mean():.4f} +/- {cv_scores[key].std():.4f}")
    base_time = time.perf_counter() - t0

    # 2. Grid search (train.csv only).
    search = GridSearchCV(build_pipeline(), PARAM_GRID, cv=make_cv(), scoring="f1_macro",
                          n_jobs=-1, return_train_score=True, refit=True, verbose=2)
    n_configs = len(ParameterGrid(PARAM_GRID))
    print(f"\ngrid search: {n_configs} configurations x 5 folds = {n_configs * 5} fits ...", flush=True)
    t0 = time.perf_counter()
    search.fit(X_train, y_train)
    search_time = time.perf_counter() - t0
    best_idx = search.best_index_
    best_std = search.cv_results_["std_test_score"][best_idx]
    cv_scores["tuned_linear_svc"] = np.array(
        [search.cv_results_[f"split{i}_test_score"][best_idx] for i in range(5)])
    print(f"grid search done in {search_time:.1f}s ({search_time / 60:.1f} min)")
    print(f"best CV macro F1 = {search.best_score_:.4f} +/- {best_std:.4f}")
    print(f"best params = {json_params(search.best_params_)}")

    cv_df = trim_cv_results(search.cv_results_)
    cv_df.to_csv(RES / "cv_results.csv", index=False, float_format="%.6f", lineterminator="\n")
    print("\nTop 10 configurations:")
    print(cv_df.head(10).drop(columns=["mean_score_time"]).to_string(index=False))

    model = search.best_estimator_
    svc = model.named_steps["svc"]
    base = cv_scores["untuned_linear_svc"]
    best = {
        "best_params": json_params(search.best_params_),
        "best_cv_macro_f1": r4(search.best_score_),
        "best_cv_macro_f1_std": r4(best_std),
        "best_cv_train_macro_f1": r4(search.cv_results_["mean_train_score"][best_idx]),
        "baseline": {
            "params": "TfidfVectorizer() + LinearSVC(random_state=42), all other parameters default",
            "cv_macro_f1": r4(base.mean()),
            "cv_macro_f1_std": r4(base.std()),
            "fold_scores": [r4(s) for s in base],
        },
        "improvement_over_baseline": r4(search.best_score_ - base.mean()),
        "n_configurations": int(n_configs),
        "param_grid": [{k: [json_value(v) for v in vals] for k, vals in g.items()} for g in PARAM_GRID],
        "cv": "StratifiedKFold(n_splits=5, shuffle=True, random_state=42)",
        "scoring": "f1_macro",
        "grid_search_runtime_seconds": round(search_time, 1),
        "baselines_runtime_seconds": round(base_time, 1),
        "final_model_vocabulary_size": len(model.named_steps["vect"].vocabulary_),
        "final_model_svc_n_iter": int(np.max(svc.n_iter_)),
        "final_model_svc_max_iter": int(svc.max_iter),
    }
    (RES / "best_params.json").write_text(json.dumps(best, indent=2) + "\n", encoding="utf-8")
    plot_f1_vs_c(cv_df, search.best_params_, RES / "cv_f1_vs_C.png")

    # 3. Refit the baselines on all of train.csv. Model selection is now finished.
    fitted = {}
    for key, m in baselines.items():
        fitted[key] = m.fit(X_train, y_train)
    fitted["tuned_linear_svc"] = model

    # 4. Final evaluation: the test set is loaded and used exactly once, here, for all four models.
    test = load("test.csv")
    X_test, y_test = test["text"], test["label"]
    preds = {key: m.predict(X_test) for key, m in fitted.items()}
    scores = model.decision_function(X_test)

    rows, reports, test_macro = [], {}, {}
    for key, y_pred in preds.items():
        met = compute_metrics(y_test, y_pred)
        test_macro[key] = f1_score(y_test, y_pred, average="macro", zero_division=0)  # unrounded
        reports[key] = report_text(y_test, y_pred)
        rows.append({"model": key,
                     "cv_macro_f1_mean": r4(cv_scores[key].mean()),
                     "cv_macro_f1_std": r4(cv_scores[key].std()),
                     "test_accuracy": met["accuracy"],
                     "test_macro_f1": met["macro_avg"]["f1"],
                     "test_negative_f1": met["per_class"]["0_negative"]["f1"]})
        print(f"\n{MODEL_LABELS[key]}\n{reports[key]}")

    # test_metrics.json: same keys as before, for the tuned model (read by src/error_analysis.py).
    y_pred = preds["tuned_linear_svc"]
    metrics = compute_metrics(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
    metrics["confusion_matrix"] = {"labels": [0, 1], "rows": "true", "cols": "predicted",
                                   "counts": cm.tolist(),
                                   "normalized_by_true": [[r4(v) for v in row]
                                                          for row in cm / cm.sum(axis=1, keepdims=True)]}
    metrics["n_test"] = int(len(test))
    metrics["classification_report"] = reports["tuned_linear_svc"]
    metrics["model"] = MODEL_LABELS["tuned_linear_svc"]
    (RES / "test_metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print(f"tuned model confusion matrix (rows = true, cols = predicted):\n{cm}")
    plot_confusion_matrix(cm, RES / "confusion_matrix.png")

    # 5. Hypothesis check and comparison table.
    hyp = {**HYPOTHESIS,
           "untuned_test_macro_f1": r4(test_macro["untuned_linear_svc"]),
           "tuned_test_macro_f1": r4(test_macro["tuned_linear_svc"]),
           "cv_gain_points": round((search.best_score_ - base.mean()) * 100, 2),
           **check_hypothesis(test_macro["untuned_linear_svc"], test_macro["tuned_linear_svc"])}
    (RES / "hypothesis_result.json").write_text(json.dumps(hyp, indent=2) + "\n", encoding="utf-8")
    table = write_comparison(rows, reports, hyp, RES / "model_comparison.csv", RES / "model_comparison.md")
    print("\nModel comparison:\n" + table.to_string(index=False))
    print(f"\nHypothesis: {hyp['verdict']}")

    # 6. Predictions for error analysis (joined to split_metadata.csv on source_row).
    pd.DataFrame({"source_row": test["source_row"], "label": y_test,
                  "predicted_label": y_pred.astype(int), "decision_score": scores}) \
        .to_csv(RES / "test_predictions.csv", index=False, lineterminator="\n")

    # 7. Coefficients.
    coef_df, names, coef = top_coefficients(model)
    coef_df.to_csv(RES / "top_coefficients.csv", index=False, lineterminator="\n")
    print("\nTop 20 coefficients per direction:")
    print(coef_df.to_string(index=False))
    neg_side, pos_side, n_neg = negation_ngrams(names, coef)
    print(f"\n{n_neg:,} multi-word features contain a negation token "
          f"({', '.join(sorted(NEGATION_TOKENS))}).")
    print("Most negative negation n-grams (feature, coef, rank among all features from the negative end):")
    for n, c, rk in neg_side:
        print(f"  {n!r:32} {c:+.4f}  rank {rk:,}")
    print("Most positive negation n-grams (feature, coef, rank from the positive end):")
    for n, c, rk in pos_side:
        print(f"  {n!r:32} {c:+.4f}  rank {rk:,}")
    print(f"\nTotal runtime {time.perf_counter() - t_start:.1f}s. Outputs written to {RES}")


if __name__ == "__main__":
    main()

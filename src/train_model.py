"""Phase 2: TF-IDF + LinearSVC sentiment model.

Usage (from the workspace root):  python src/train_model.py

Steps
  1. Load train.csv / test.csv (keep_default_na=False). The only predictor is `text`.
  2. Baseline: default TfidfVectorizer + LinearSVC, 5-fold stratified CV on train.csv.
  3. GridSearchCV over the Pipeline (vectorizer refit inside every training fold), train.csv only.
  4. Evaluate the single best (refit) model ONCE on test.csv.
  5. Save metrics, plots, top coefficients and per-review test predictions to results/.

The test set is read only after model selection has finished, and used exactly once.
"""
import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # write PNG files without needing a display
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             precision_recall_fscore_support)
from sklearn.model_selection import (GridSearchCV, ParameterGrid, StratifiedKFold,
                                     cross_val_score)
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
RES = ROOT / "results"
SEED = 42
CLASS_NAMES = ["negative", "positive"]  # label 0, label 1

PARAM_GRID = {
    "tfidf__ngram_range": [(1, 1), (1, 2)],
    "tfidf__min_df": [1, 2, 5],
    "tfidf__sublinear_tf": [True, False],
    "svc__C": [0.01, 0.1, 1, 10],
    "svc__class_weight": [None, "balanced"],
}

# Tokens that mark negation. The default TfidfVectorizer token pattern keeps only tokens of
# 2+ word characters, so "don't" becomes "don" (the "t" is dropped) and "didn't" becomes "didn".
NEGATION_TOKENS = {"not", "no", "never", "nothing", "don", "didn", "doesn", "isn", "wasn",
                   "won", "wouldn", "couldn", "shouldn", "aren", "weren", "can", "cannot"}

# Chart colors (reference dataviz palette): blue/orange categorical slots, blue sequential ramp.
INK, INK_2 = "#191919", "#666666"
BLUE, ORANGE = "#257de0", "#f47230"
BLUE_RAMP = LinearSegmentedColormap.from_list(
    "blue_ramp", ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#2370cd", "#0f4a96", "#0e3d7e"])


def build_pipeline():
    """TF-IDF inside the Pipeline, so it is fit only on the data passed to .fit (the training folds)."""
    return Pipeline([
        ("tfidf", TfidfVectorizer()),
        ("svc", LinearSVC(random_state=SEED)),
    ])


def make_cv():
    return StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)


def load(name):
    df = pd.read_csv(PROC / name, keep_default_na=False)
    assert list(df.columns) == ["source_row", "text", "label"], df.columns
    return df


def r4(x):
    return round(float(x), 4)


def trim_cv_results(cv_results):
    cols = [f"param_{p}" for p in PARAM_GRID] + [
        "mean_test_score", "std_test_score", "rank_test_score",
        "mean_train_score", "std_train_score", "mean_fit_time", "mean_score_time"]
    df = pd.DataFrame(cv_results)[cols].copy()
    df.columns = [c.removeprefix("param_") for c in df.columns]
    df["tfidf__ngram_range"] = df["tfidf__ngram_range"].astype(str)
    # pandas 3 stores class_weight=None as a missing value; write it as the string "None".
    df["svc__class_weight"] = df["svc__class_weight"].fillna("None")
    return df.sort_values(["rank_test_score", "mean_test_score"], ascending=[True, False])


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
    fig.suptitle(f"Confusion matrix on test set (n = {cm.sum():,})", fontsize=12, color=INK)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_f1_vs_c(cv_df, best_params, path):
    """CV macro F1 against C with every other parameter fixed at its best value."""
    mask = np.ones(len(cv_df), dtype=bool)
    fixed = []
    for p in PARAM_GRID:
        if p == "svc__C":
            continue
        mask &= cv_df[p].astype(str).values == str(best_params[p])
        fixed.append(f"{p.split('__')[1]}={best_params[p]}")
    sub = cv_df[mask].sort_values("svc__C")
    c = sub["svc__C"].astype(float).values

    fig, ax = plt.subplots(figsize=(7, 4.5))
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
    ax.set_title("Macro F1 vs C (5-fold CV on train.csv)", fontsize=12, color=INK, loc="left", pad=22)
    ax.text(0, 1.02, "Fixed: " + ", ".join(fixed), transform=ax.transAxes, fontsize=8, color=INK_2)
    ax.grid(axis="y", color="#e6e6e6", lw=0.8)
    ax.tick_params(colors=INK_2)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def top_coefficients(model, k=20):
    names = model.named_steps["tfidf"].get_feature_names_out()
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


def main():
    RES.mkdir(exist_ok=True)
    train = load("train.csv")
    X_train, y_train = train["text"], train["label"]
    print(f"train: {len(train):,} rows, negatives = {(y_train == 0).sum():,}")

    # 1. Baseline: default parameters, same CV splits and metric.
    t0 = time.perf_counter()
    base_scores = cross_val_score(build_pipeline(), X_train, y_train, cv=make_cv(),
                                  scoring="f1_macro", n_jobs=-1)
    base_time = time.perf_counter() - t0
    print(f"baseline CV macro F1 = {base_scores.mean():.4f} +/- {base_scores.std():.4f} ({base_time:.1f}s)")

    # 2. Grid search (train.csv only).
    search = GridSearchCV(build_pipeline(), PARAM_GRID, cv=make_cv(), scoring="f1_macro",
                          n_jobs=-1, return_train_score=True, refit=True)
    n_configs = len(ParameterGrid(PARAM_GRID))
    print(f"grid search: {n_configs} configurations x 5 folds = {n_configs * 5} fits ...")
    t0 = time.perf_counter()
    search.fit(X_train, y_train)
    search_time = time.perf_counter() - t0
    best_idx = search.best_index_
    best_std = search.cv_results_["std_test_score"][best_idx]
    print(f"grid search done in {search_time:.1f}s")
    print(f"best CV macro F1 = {search.best_score_:.4f} +/- {best_std:.4f}")
    print(f"best params = {search.best_params_}")

    cv_df = trim_cv_results(search.cv_results_)
    cv_df.to_csv(RES / "cv_results.csv", index=False, float_format="%.6f", lineterminator="\n")
    print("\nTop 10 configurations:")
    print(cv_df.head(10).to_string(index=False))

    model = search.best_estimator_
    svc = model.named_steps["svc"]
    best = {
        "best_params": {k: (list(v) if isinstance(v, tuple) else v) for k, v in search.best_params_.items()},
        "best_cv_macro_f1": r4(search.best_score_),
        "best_cv_macro_f1_std": r4(best_std),
        "best_cv_train_macro_f1": r4(search.cv_results_["mean_train_score"][best_idx]),
        "baseline": {
            "params": "TfidfVectorizer() + LinearSVC(random_state=42), all other parameters default",
            "cv_macro_f1": r4(base_scores.mean()),
            "cv_macro_f1_std": r4(base_scores.std()),
            "fold_scores": [r4(s) for s in base_scores],
        },
        "improvement_over_baseline": r4(search.best_score_ - base_scores.mean()),
        "n_configurations": int(n_configs),
        "cv": "StratifiedKFold(n_splits=5, shuffle=True, random_state=42)",
        "scoring": "f1_macro",
        "grid_search_runtime_seconds": round(search_time, 1),
        "baseline_runtime_seconds": round(base_time, 1),
        "final_model_vocabulary_size": len(model.named_steps["tfidf"].vocabulary_),
        "final_model_svc_n_iter": int(np.max(svc.n_iter_)),
        "final_model_svc_max_iter": int(svc.max_iter),
    }
    (RES / "best_params.json").write_text(json.dumps(best, indent=2) + "\n", encoding="utf-8")
    plot_f1_vs_c(cv_df, search.best_params_, RES / "cv_f1_vs_C.png")

    # 3. Final evaluation: the test set is loaded and used exactly once, here.
    test = load("test.csv")
    X_test, y_test = test["text"], test["label"]
    y_pred = model.predict(X_test)
    scores = model.decision_function(X_test)

    metrics = compute_metrics(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
    metrics["confusion_matrix"] = {"labels": [0, 1], "rows": "true", "cols": "predicted",
                                   "counts": cm.tolist(),
                                   "normalized_by_true": [[r4(v) for v in row]
                                                          for row in cm / cm.sum(axis=1, keepdims=True)]}
    metrics["n_test"] = int(len(test))
    report = classification_report(y_test, y_pred, labels=[0, 1],
                                   target_names=["negative (0)", "positive (1)"], digits=4)
    metrics["classification_report"] = report
    (RES / "test_metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print("\nTest set classification report:\n" + report)
    print(f"confusion matrix (rows = true, cols = predicted):\n{cm}")
    plot_confusion_matrix(cm, RES / "confusion_matrix.png")

    # 4. Predictions for error analysis (joined to split_metadata.csv on source_row).
    pd.DataFrame({"source_row": test["source_row"], "label": y_test,
                  "predicted_label": y_pred.astype(int), "decision_score": scores}) \
        .to_csv(RES / "test_predictions.csv", index=False, lineterminator="\n")

    # 5. Coefficients.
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
    print(f"\nDone. Outputs written to {RES}")


if __name__ == "__main__":
    main()

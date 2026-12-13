"""Error analysis of the final TF-IDF + LinearSVC model on the held-out test set.

Analysis only: reads the saved test predictions, joins them with the cleaned text and the raw
review fields, and summarises where the model goes wrong. Nothing is retrained.

Outputs (all under results/):
  error_analysis_summary.json, misclassified_reviews.csv, error_examples.md,
  error_rate_by_rating.png, error_rate_by_length.png
"""
import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from preprocess import is_rating_only_title  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
PRED_PATH = RESULTS / "test_predictions.csv"
TEST_PATH = ROOT / "data" / "processed" / "test.csv"
META_PATH = ROOT / "data" / "processed" / "split_metadata.csv"

METRICS_PATH = RESULTS / "test_metrics.json"

CSV_KW = dict(index=False, encoding="utf-8", lineterminator="\n")


def expected_confusion_matrix():
    """Confusion matrix saved by train_model.py (rows = true, cols = predicted).

    Read from results/test_metrics.json, so the analysis re-runs after any retrain.
    """
    metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    return metrics["confusion_matrix"]["counts"]

NEGATION_WORDS = {"not", "no", "never", "don't", "doesn't", "didn't", "isn't", "wasn't", "won't",
                  "can't", "cannot", "couldn't", "wouldn't", "nothing", "nor"}
CONTRAST_WORDS = {"but", "however", "although", "though", "except", "unfortunately", "yet"}
RETURN_WORDS = {"return", "returned", "returning", "refund"}

LENGTH_BINS = ["1-5", "6-20", "21-50", "51-100", "101+"]
FLAGS = ["has_negation", "has_contrast", "title_was_rating_only", "mentions_return_refund",
         "has_question_mark"]
RATINGS = [1, 2, 4, 5]


# ------------------------------------------------------------------ small helpers
def tokens(text):
    """Lowercased word tokens; apostrophes are kept inside words (don't) and curly ones normalised."""
    return re.findall(r"[a-z0-9]+(?:'[a-z]+)?", str(text).lower().replace("’", "'"))


def has_any_word(text, words):
    """True if any whole-word token of `text` is in `words` ('notable' does not match 'not')."""
    return any(t in words for t in tokens(text))


def error_type(label, pred):
    """FP = true 0 predicted 1; FN = true 1 predicted 0; otherwise 'correct'."""
    if label == 0 and pred == 1:
        return "FP"
    if label == 1 and pred == 0:
        return "FN"
    return "correct"


def length_bin(n_words):
    if n_words <= 5:
        return "1-5"
    if n_words <= 20:
        return "6-20"
    if n_words <= 50:
        return "21-50"
    if n_words <= 100:
        return "51-100"
    return "101+"


def confidence_level(abs_score):
    if abs_score >= 1.0:
        return "high"
    if abs_score >= 0.5:
        return "medium"
    return "low"


# ------------------------------------------------------------------ build the joined frame
def load_joined():
    pred = pd.read_csv(PRED_PATH, keep_default_na=False)
    test = pd.read_csv(TEST_PATH, keep_default_na=False)
    meta = pd.read_csv(META_PATH, keep_default_na=False)
    meta = meta[meta["split"] == "test"]

    assert len(pred) == len(test) == len(meta) == 10_000, "expected 10,000 rows in each input"
    assert set(pred["source_row"]) == set(test["source_row"]) == set(meta["source_row"]), \
        "source_row sets differ between inputs"
    assert pred["source_row"].is_unique and test["source_row"].is_unique and meta["source_row"].is_unique

    df = pred.merge(test.rename(columns={"label": "label_test"}), on="source_row", how="inner")
    df = df.merge(meta[["source_row", "rating", "title_raw", "text_raw"]], on="source_row", how="inner")
    assert len(df) == 10_000
    assert (df["label"] == df["label_test"]).all(), "prediction labels disagree with test.csv"
    assert (df["rating"].map({1: 0, 2: 0, 4: 1, 5: 1}) == df["label"]).all(), "rating/label mismatch"
    return df.drop(columns="label_test")


def add_derived(df):
    df = df.copy()
    df["error_type"] = [error_type(l, p) for l, p in zip(df["label"], df["predicted_label"])]
    df["correct"] = df["error_type"] == "correct"
    df["n_words"] = df["text"].map(lambda t: len(str(t).split()))
    df["length_bin"] = df["n_words"].map(length_bin)
    df["abs_score"] = df["decision_score"].abs()
    df["confidence"] = df["abs_score"].map(confidence_level)
    df["title_was_rating_only"] = df["title_raw"].map(is_rating_only_title)
    df["has_negation"] = df["text"].map(lambda t: has_any_word(t, NEGATION_WORDS))
    df["has_contrast"] = df["text"].map(lambda t: has_any_word(t, CONTRAST_WORDS))
    df["has_question_mark"] = df["text"].str.contains("?", regex=False)
    df["mentions_return_refund"] = df["text"].map(lambda t: has_any_word(t, RETURN_WORDS))
    return df


# ------------------------------------------------------------------ summary
def rate(errors, n):
    return round(errors / n, 4) if n else 0.0


def group_stats(df, col, order):
    """n, n_errors and error_rate for each value of `col`, in the given order."""
    out = {}
    for v in order:
        sub = df[df[col] == v]
        n_err = int((~sub["correct"]).sum())
        out[str(v)] = {"n_reviews": int(len(sub)), "n_errors": n_err,
                       "error_rate": rate(n_err, len(sub))}
    return out


def flag_stats(df):
    """Error rate when each flag is True vs False."""
    out = {}
    for flag in FLAGS:
        entry = {}
        for val in (True, False):
            sub = df[df[flag] == val]
            n_err = int((~sub["correct"]).sum())
            entry[f"{flag}={val}"] = {"n_reviews": int(len(sub)), "n_errors": n_err,
                                      "error_rate": rate(n_err, len(sub))}
        out[flag] = entry
    return out


def build_summary(df, expected_cm):
    errs = df[~df["correct"]]
    n_fp = int((df["error_type"] == "FP").sum())
    n_fn = int((df["error_type"] == "FN").sum())
    cm = [[int(((df.label == a) & (df.predicted_label == b)).sum()) for b in (0, 1)] for a in (0, 1)]
    assert cm == expected_cm, f"confusion matrix {cm} != test_metrics.json {expected_cm}"
    assert n_fp == cm[0][1] and n_fn == cm[1][0]

    summary = {
        "totals": {"n_test": int(len(df)), "n_errors": int(len(errs)), "n_FP": n_fp, "n_FN": n_fn,
                   "error_rate": rate(len(errs), len(df)), "confusion_matrix": cm},
        "by_rating": group_stats(df, "rating", RATINGS),
        "by_length_bin": group_stats(df, "length_bin", LENGTH_BINS),
        "confidence_counts": {
            et: {c: int(((errs.error_type == et) & (errs.confidence == c)).sum())
                 for c in ("high", "medium", "low")} for et in ("FP", "FN")},
        "flags": flag_stats(df),
        # Same comparisons within each true label. Negative reviews are misclassified far more
        # often than positive ones, so an overall flag effect can partly be a class-mix effect;
        # comparing within a label removes that.
        "within_label": {
            name: {"n_reviews": int((df.label == lab).sum()),
                   "error_rate": rate(int((~df[df.label == lab]["correct"]).sum()),
                                      int((df.label == lab).sum())),
                   "flags": flag_stats(df[df.label == lab]),
                   "by_length_bin": group_stats(df[df.label == lab], "length_bin", LENGTH_BINS)}
            for lab, name in ((0, "negative (label 0)"), (1, "positive (label 1)"))},
        "median_n_words": {"errors": float(errs["n_words"].median()),
                           "correct": float(df[df["correct"]]["n_words"].median())},
        "near_boundary_share": {},
    }
    # 2-star (for FP) and 4-star (for FN) are the ratings nearest the excluded 3-star boundary.
    for et, star in (("FP", 2), ("FN", 4)):
        sub = errs[errs.error_type == et]
        k = int((sub["rating"] == star).sum())
        summary["near_boundary_share"][et] = {"boundary_rating": star, "n": int(len(sub)),
                                              "n_boundary_rating": k, "share": rate(k, len(sub))}
    return summary


# ------------------------------------------------------------------ outputs
def misclassified_table(df):
    cols = ["source_row", "error_type", "rating", "label", "predicted_label", "decision_score",
            "confidence", "n_words", "has_negation", "has_contrast", "title_was_rating_only",
            "mentions_return_refund", "has_question_mark", "title_raw", "text_raw", "text"]
    errs = df[~df["correct"]].copy()
    errs = errs.sort_values(["error_type", "abs_score", "source_row"],
                            ascending=[True, False, True], kind="mergesort")
    return errs[cols]


def truncate(s, n=400):
    s = str(s).replace("\r", " ").replace("\n", " ")
    return s if len(s) <= n else s[:n] + "…"


def md_table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    lines += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(lines)


def example_block(rows):
    out = []
    for r in rows.itertuples():
        title = str(r.title_raw).replace("|", "\\|")
        out.append(f"- **source_row {r.source_row}** | {r.error_type} | rating {r.rating} | "
                   f"score {r.decision_score:.4f} | title: {title!r}\n  > {truncate(r.text_raw)}")
    return "\n".join(out)


def write_examples_md(df, summary, path):
    errs = misclassified_table(df)
    t = summary["totals"]
    md = ["# Error analysis examples", "",
          f"Test set: {t['n_test']} reviews, {t['n_errors']} errors "
          f"({t['n_FP']} FP, {t['n_FN']} FN), error rate {t['error_rate']:.4f}.", "",
          "## Error rate by star rating", "",
          md_table(["rating", "reviews", "errors", "error_rate"],
                   [[k, v["n_reviews"], v["n_errors"], f"{v['error_rate']:.4f}"]
                    for k, v in summary["by_rating"].items()]), "",
          "## Error rate by length (words in cleaned text)", "",
          md_table(["length_bin", "reviews", "errors", "error_rate"],
                   [[k, v["n_reviews"], v["n_errors"], f"{v['error_rate']:.4f}"]
                    for k, v in summary["by_length_bin"].items()]), "",
          "## Errors by confidence (|decision_score|: high >= 1.0, medium 0.5-1.0, low < 0.5)", "",
          md_table(["error_type", "high", "medium", "low"],
                   [[et] + [c[k] for k in ("high", "medium", "low")]
                    for et, c in summary["confidence_counts"].items()]), "",
          "## Flag comparison (error rate when flag is True vs False)", ""]
    rows = []
    for flag, e in summary["flags"].items():
        a, b = e[f"{flag}=True"], e[f"{flag}=False"]
        rows.append([flag, a["n_reviews"], a["n_errors"], f"{a['error_rate']:.4f}",
                     b["n_reviews"], b["n_errors"], f"{b['error_rate']:.4f}"])
    md += [md_table(["flag", "n True", "errors True", "rate True", "n False", "errors False",
                     "rate False"], rows), "",
           f"Median words: errors {summary['median_n_words']['errors']}, "
           f"correct {summary['median_n_words']['correct']}.", ""]
    md += ["## Within-label comparisons (removes the class-mix effect)", "",
           "Negative reviews are misclassified more often than positive ones overall, so each "
           "comparison below is repeated within each true label.", ""]
    for name, lab in summary["within_label"].items():
        md += [f"### {name}: {lab['n_reviews']} reviews, error rate {lab['error_rate']:.4f}", ""]
        rows = []
        for flag, e in lab["flags"].items():
            a, b = e[f"{flag}=True"], e[f"{flag}=False"]
            rows.append([flag, a["n_reviews"], f"{a['error_rate']:.4f}",
                         b["n_reviews"], f"{b['error_rate']:.4f}"])
        md += [md_table(["flag", "n True", "rate True", "n False", "rate False"], rows), "",
               md_table(["length_bin", "reviews", "errors", "error_rate"],
                        [[k, v["n_reviews"], v["n_errors"], f"{v['error_rate']:.4f}"]
                         for k, v in lab["by_length_bin"].items()]), ""]
    for et, b in summary["near_boundary_share"].items():
        md.append(f"- {et}: {b['n_boundary_rating']}/{b['n']} are {b['boundary_rating']}-star "
                  f"(share {b['share']:.4f}).")
    md += ["", "## 15 most confident false positives (true negative, predicted positive)", "",
           example_block(errs[errs.error_type == "FP"].head(15)), "",
           "## 15 most confident false negatives (true positive, predicted negative)", "",
           example_block(errs[errs.error_type == "FN"].head(15)), "",
           "## 10 borderline errors (lowest |decision_score|, FP and FN combined)", "",
           example_block(df[~df["correct"]].sort_values(["abs_score", "source_row"],
                                                         kind="mergesort").head(10)), "",
           "## Interpretation", "",
           "See `results/error_analysis_interpretation.md` (written by hand; this file is "
           "regenerated by `src/error_analysis.py`).", ""]
    path.write_text("\n".join(md), encoding="utf-8", newline="\n")


def bar_plot(stats, xlabel, title, path):
    labels = list(stats)
    rates = [stats[k]["error_rate"] * 100 for k in labels]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    bars = ax.bar(labels, rates, color="#3b6ea5", width=0.6)
    for bar, k in zip(bars, labels):
        s = stats[k]
        ax.annotate(f"{s['n_errors']}/{s['n_reviews']}", (bar.get_x() + bar.get_width() / 2,
                    bar.get_height()), ha="center", va="bottom", fontsize=9,
                    xytext=(0, 3), textcoords="offset points")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Error rate (%)")
    ax.set_title(title)
    ax.set_ylim(0, max(rates) * 1.15)
    ax.spines[["top", "right"]].set_visible(False)
    ax.yaxis.grid(True, alpha=0.3)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ------------------------------------------------------------------ main
def main():
    df = add_derived(load_joined())
    summary = build_summary(df, expected_confusion_matrix())

    (RESULTS / "error_analysis_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8", newline="\n")
    errs = misclassified_table(df)
    errs.to_csv(RESULTS / "misclassified_reviews.csv", **CSV_KW)
    write_examples_md(df, summary, RESULTS / "error_examples.md")
    bar_plot(summary["by_rating"], "Star rating", "Test error rate by star rating",
             RESULTS / "error_rate_by_rating.png")
    bar_plot(summary["by_length_bin"], "Review length (words, cleaned text)",
             "Test error rate by review length", RESULTS / "error_rate_by_length.png")

    t = summary["totals"]
    print(f"n_test={t['n_test']} n_errors={t['n_errors']} FP={t['n_FP']} FN={t['n_FN']} "
          f"error_rate={t['error_rate']:.4f}")
    print("\nBy rating:")
    for k, v in summary["by_rating"].items():
        print(f"  {k}: n={v['n_reviews']} errors={v['n_errors']} rate={v['error_rate']:.4f}")
    print("\nBy length bin:")
    for k, v in summary["by_length_bin"].items():
        print(f"  {k}: n={v['n_reviews']} errors={v['n_errors']} rate={v['error_rate']:.4f}")
    print("\nConfidence counts:", json.dumps(summary["confidence_counts"]))
    print("\nFlags (True vs False):")
    for flag, e in summary["flags"].items():
        a, b = e[f"{flag}=True"], e[f"{flag}=False"]
        print(f"  {flag}: True n={a['n_reviews']} err={a['n_errors']} rate={a['error_rate']:.4f} | "
              f"False n={b['n_reviews']} err={b['n_errors']} rate={b['error_rate']:.4f}")
    for name, lab in summary["within_label"].items():
        print(f"\nWithin {name} (error rate {lab['error_rate']:.4f}):")
        for flag, e in lab["flags"].items():
            a, b = e[f"{flag}=True"], e[f"{flag}=False"]
            print(f"  {flag}: True n={a['n_reviews']} rate={a['error_rate']:.4f} | "
                  f"False n={b['n_reviews']} rate={b['error_rate']:.4f}")
        print("  length:", {k: v["error_rate"] for k, v in lab["by_length_bin"].items()})
    print("\nMedian n_words:", summary["median_n_words"])
    print("Near-boundary share:", json.dumps(summary["near_boundary_share"]))


if __name__ == "__main__":
    main()

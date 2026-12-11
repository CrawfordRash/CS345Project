"""Data preparation for binary sentiment classification (Amazon Health & Personal Care).

Pipeline: load -> drop neutral -> drop missing text -> dedupe exact reviews ->
label -> combine title+text -> clean -> eligible set -> stratified 50k sample ->
stratified 80/20 split -> CSV outputs + summaries.

No vectorisation or model training happens here.
"""
import gzip
import hashlib
import html
import json
import platform
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "Health_and_Personal_Care.jsonl.gz"
PROC = ROOT / "data" / "processed"
RESULTS = ROOT / "results"
URL = ("https://mcauleylab.ucsd.edu/public_datasets/data/amazon_2023/raw/"
       "review_categories/Health_and_Personal_Care.jsonl.gz")

RANDOM_SEED = 42
SAMPLE_SIZE = 50_000
TEST_SIZE = 0.2

KEEP_COLS = ["source_row", "rating", "title", "text", "user_id", "asin",
             "parent_asin", "timestamp"]
DUP_KEY = ["user_id", "asin", "timestamp", "_title", "text"]

# Output CSV settings (fixed so file hashes match across operating systems).
CSV_KW = dict(index=False, encoding="utf-8", lineterminator="\n")

_TAG_RE = re.compile(r"<[^>]+>")
_URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
_WS_RE = re.compile(r"\s+")

# Titles that consist ONLY of a star rating, e.g. Amazon's auto-generated "Five Stars" / "One Star"
# (filled in when the reviewer wrote no title) or a user-typed "5 stars!". Such a title is the
# rating itself written as text, so keeping it would leak the label into the predictor. These
# titles are treated as missing; the review body is kept. Titles with any other words
# (e.g. "5 star product") are left unchanged.
_RATING_ONLY_TITLE_RE = re.compile(
    r"\s*(zero|no|one|two|three|four|five|[0-5](\.5)?)\s*stars?\s*[!.]*\s*", re.IGNORECASE)


def is_rating_only_title(title):
    """True if the title is nothing but a star rating (see _RATING_ONLY_TITLE_RE)."""
    return isinstance(title, str) and _RATING_ONLY_TITLE_RE.fullmatch(title) is not None


# ----------------------------------------------------------------- helpers
def pct(n, d):
    return round(100.0 * n / d, 4) if d else 0.0


def class_counts(df):
    """Class counts and percentages (4 dp) for a frame with a 0/1 `label`."""
    total = len(df)
    neg = int((df["label"] == 0).sum())
    pos = int((df["label"] == 1).sum())
    return {"total": total, "negative": neg, "positive": pos,
            "negative_pct": pct(neg, total), "positive_pct": pct(pos, total)}


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def is_blank(v):
    """True for None / NaN / non-string / whitespace-only values."""
    return not isinstance(v, str) or v.strip() == ""


# ------------------------------------------------------------------- steps
def load_raw(path):
    """Read the .jsonl.gz line by line; `source_row` = 0-based line number."""
    rows = []
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for i, line in enumerate(f):
            r = json.loads(line)
            rows.append((i, r.get("rating"), r.get("title"), r.get("text"),
                         r.get("user_id"), r.get("asin"),
                         r.get("parent_asin"), r.get("timestamp")))
    return pd.DataFrame(rows, columns=KEEP_COLS)


def drop_neutral(df):
    """Remove rating == 3. Raise if any rating is outside 1..5."""
    r = pd.to_numeric(df["rating"], errors="coerce")
    bad = ~r.isin([1, 2, 3, 4, 5])
    if bad.any():
        raise ValueError(
            f"{int(bad.sum())} rows have a rating outside 1-5: "
            f"{sorted(map(str, df.loc[bad, 'rating'].unique()))[:10]}")
    df = df.assign(rating=r.astype(int))
    return df[df["rating"] != 3].copy()


def drop_missing_text(df):
    """Remove rows whose raw text is missing/None/whitespace-only."""
    return df[~df["text"].map(is_blank)].copy()


def add_label(df):
    """1,2 -> 0 (negative); 4,5 -> 1 (positive)."""
    return df.assign(label=(df["rating"] >= 4).astype(int))


def dedupe_exact(df):
    """Handle exact duplicate reviews on (user_id, asin, timestamp, title, text).

    Same-label groups keep the first occurrence (lowest source_row).
    Groups with conflicting sentiment labels are removed entirely.
    Expects `label` to exist. Returns (df, stats).
    """
    df = df.sort_values("source_row").reset_index(drop=True)
    df = df.assign(_title=df["title"].map(lambda t: t if isinstance(t, str) else ""))
    gid = df.groupby(DUP_KEY, sort=False, dropna=False).ngroup()
    g = df.assign(_gid=gid).groupby("_gid")
    size = g["source_row"].transform("size")
    n_labels = g["label"].transform("nunique")
    n_ratings = g["rating"].transform("nunique")
    in_dup = size > 1
    conflict = in_dup & (n_labels > 1)

    stats = {
        "duplicate_groups": int(gid[in_dup].nunique()),
        "duplicate_surplus_rows_all_groups": int((size[in_dup] - 1).groupby(gid[in_dup]).first().sum()),
        "groups_same_label_different_rating": int(gid[in_dup & ~conflict & (n_ratings > 1)].nunique()),
        "groups_same_label": int(gid[in_dup & ~conflict].nunique()),
        "conflicting_label_groups": int(gid[conflict].nunique()),
        "rows_in_conflicting_label_groups": int(conflict.sum()),
    }
    keep = ~conflict
    surplus = keep & df.assign(_c=conflict).duplicated(DUP_KEY, keep="first")
    stats["surplus_rows_removed_same_label_groups"] = int(surplus.sum())
    out = df[keep & ~surplus].drop(columns="_title").reset_index(drop=True)
    return out, stats


def clean_text(s):
    """Light cleaning; keeps stopwords, punctuation, numbers and negations."""
    s = html.unescape(s)
    s = _TAG_RE.sub(" ", s)
    s = _URL_RE.sub(" ", s)
    s = s.lower()
    return _WS_RE.sub(" ", s).strip()


def combine_and_clean(df):
    """Build `combined` (title + ' ' + text), clean it, drop empty-body rows.

    Returns (df, stats). A review whose cleaned BODY is empty is treated as
    having missing text, even if its title is non-empty. Rating-only titles
    ("Five Stars") are dropped from the combined text but kept in `title_raw`.
    """
    df = df.copy()
    titles = df["title"].map(lambda t: t if isinstance(t, str) else "")
    rating_only = titles.map(is_rating_only_title)
    model_titles = titles.where(~rating_only, "")
    body = df["text"].map(clean_text)
    combined = (model_titles + " " + df["text"]).map(clean_text)
    stats = {"rating_only_titles_removed": int(rating_only[body != ""].sum()),
             "empty_cleaned_body": int((body == "").sum()),
             "empty_cleaned_combined": int((combined == "").sum())}
    df["title_raw"] = titles  # original title, for error analysis only
    df["clean_text"] = combined
    df = df[body != ""].copy()
    return df, stats


def stratified_sample_and_split(eligible, sample_size, seed, test_size=TEST_SIZE):
    """Sort by source_row, stratified sample, then stratified train/test split."""
    if len(eligible) < sample_size:
        raise ValueError(f"Only {len(eligible)} eligible rows; need {sample_size}.")
    eligible = eligible.sort_values("source_row").reset_index(drop=True)
    sample, _ = train_test_split(eligible, train_size=sample_size,
                                 stratify=eligible["label"], random_state=seed)
    train, test = train_test_split(sample, test_size=test_size,
                                   stratify=sample["label"], random_state=seed)
    return sample, train, test


def prepare(raw, sample_size=SAMPLE_SIZE, seed=RANDOM_SEED, log=print):
    """Run all steps on a raw DataFrame. Returns (eligible, sample, train, test, steps)."""
    steps = {"raw_rows": len(raw)}
    log(f"raw rows: {len(raw):,}")

    df = drop_neutral(raw)
    steps["removed_neutral"] = steps["raw_rows"] - len(df)
    steps["original_non_neutral"] = class_counts(add_label(df))
    log(f"removed neutral (rating 3): {steps['removed_neutral']:,}")

    n = len(df)
    df = drop_missing_text(df)
    steps["removed_missing_or_blank_text"] = n - len(df)
    log(f"removed missing/blank raw text: {steps['removed_missing_or_blank_text']:,}")

    df = add_label(df)
    n = len(df)
    df, dstats = dedupe_exact(df)
    steps["duplicates"] = dstats
    steps["removed_duplicates_total"] = n - len(df)
    log(f"duplicate stats: {dstats}")
    log(f"removed by dedupe (surplus + conflicting): {n - len(df):,}")

    n = len(df)
    df, cstats = combine_and_clean(df)
    steps["cleaning"] = cstats
    steps["removed_empty_cleaned_body"] = n - len(df)
    log(f"rating-only titles dropped from text: {cstats['rating_only_titles_removed']:,}")
    log(f"removed empty cleaned body: {n - len(df):,} "
        f"(empty cleaned combined: {cstats['empty_cleaned_combined']:,})")

    eligible = df.sort_values("source_row").reset_index(drop=True)
    steps["eligible"] = class_counts(eligible)
    log(f"eligible: {steps['eligible']}")

    sample, train, test = stratified_sample_and_split(eligible, sample_size, seed)
    steps["sample"] = class_counts(sample)
    steps["train"] = class_counts(train)
    steps["test"] = class_counts(test)
    return eligible, sample, train, test, steps


# ----------------------------------------------------------------- leakage
def leakage_report(train, test, eligible):
    """Investigate identical cleaned texts shared between train and test.

    Informational only: nothing is removed based on this.
    """
    tr_groups = {t: g for t, g in train.groupby("clean_text", sort=False)}
    te_text_counts = test["clean_text"].value_counts()
    affected = test[test["clean_text"].isin(tr_groups)]
    words = affected["clean_text"].str.split().str.len()

    diff_label = same_user_rows = same_prod_rows = 0
    only_diff_user_rows = only_diff_prod_rows = 0
    pair_same_user = pair_diff_user = pair_same_prod = pair_diff_prod = 0
    examples = []
    for r in affected.sort_values("source_row").itertuples():
        m = tr_groups[r.clean_text]
        su = m["user_id"] == r.user_id
        sp = m["parent_asin"] == r.parent_asin
        diff_label += int((m["label"] != r.label).any())
        same_user_rows += int(su.any())
        same_prod_rows += int(sp.any())
        only_diff_user_rows += int(not su.any())
        only_diff_prod_rows += int(not sp.any())
        pair_same_user += int(su.sum()); pair_diff_user += int((~su).sum())
        pair_same_prod += int(sp.sum()); pair_diff_prod += int((~sp).sum())
        if len(examples) < 5 and len(r.clean_text.split()) >= 10:
            examples.append({
                "text": r.clean_text[:200],
                "test_source_row": int(r.source_row),
                "train_source_rows": [int(x) for x in m["source_row"].tolist()[:5]],
                "test_label": int(r.label),
                "train_labels": [int(x) for x in m["label"].tolist()[:5]],
                "same_user": bool(su.any()),
                "same_product": bool(sp.any()),
            })

    cross = [(t, len(tr_groups[t]), int(c)) for t, c in te_text_counts.items()
             if t in tr_groups]
    cross.sort(key=lambda x: (-(x[1] + x[2]), x[0]))
    top10 = [{"text": t[:200], "train_count": a, "test_count": b, "total": a + b}
             for t, a, b in cross[:10]]

    vc = eligible["clean_text"].value_counts()
    rep = vc[vc > 1]
    n_aff = len(affected)
    return {
        "test_rows": len(test),
        "test_rows_with_text_in_train": n_aff,
        "test_rows_with_text_in_train_pct": pct(n_aff, len(test)),
        "affected_rows_ge_5_words": int((words >= 5).sum()),
        "affected_rows_ge_10_words": int((words >= 10).sum()),
        "affected_rows_with_different_label_match_in_train": diff_label,
        "affected_rows_with_any_same_user_match": same_user_rows,
        "affected_rows_with_only_different_user_matches": only_diff_user_rows,
        "affected_rows_with_any_same_parent_asin_match": same_prod_rows,
        "affected_rows_with_only_different_parent_asin_matches": only_diff_prod_rows,
        "match_pairs_same_user": pair_same_user,
        "match_pairs_different_user": pair_diff_user,
        "match_pairs_same_parent_asin": pair_same_prod,
        "match_pairs_different_parent_asin": pair_diff_prod,
        "top10_cross_split_repeated_texts": top10,
        "examples_ge_10_words": examples,
        "eligible_distinct_cleaned_texts_occurring_more_than_once": int(len(rep)),
        "eligible_rows_sharing_cleaned_text_with_another_row": int(rep.sum()),
    }


# ------------------------------------------------------------------ outputs
def write_outputs(train, test):
    PROC.mkdir(parents=True, exist_ok=True)
    for name, df in (("train", train), ("test", test)):
        # Model file: cleaned combined text only (raw `text` is NOT included).
        out = df[["source_row", "clean_text", "label"]].rename(columns={"clean_text": "text"})
        out.to_csv(PROC / f"{name}.csv", **CSV_KW)
    meta = pd.concat([train.assign(split="train"), test.assign(split="test")])
    meta = meta.rename(columns={"text": "text_raw"})
    meta[["source_row", "split", "rating", "title_raw", "text_raw"]].to_csv(
        PROC / "split_metadata.csv", **CSV_KW)


def main():
    t0 = time.perf_counter()
    raw = load_raw(RAW)
    eligible, sample, train, test, steps = prepare(raw)
    leak = leakage_report(train, test, eligible)
    write_outputs(train, test)

    files = {n: PROC / n for n in ("train.csv", "test.csv", "split_metadata.csv")}
    sizes = {n: p.stat().st_size for n, p in files.items()}
    hashes = {n: sha256_file(p) for n, p in files.items()}
    raw_sha, raw_size = sha256_file(RAW), RAW.stat().st_size

    prop = {
        "eligible_positive_pct": steps["eligible"]["positive_pct"],
        "sample_positive_pct": steps["sample"]["positive_pct"],
        "difference_sample_minus_eligible_positive_pct_points": round(
            steps["sample"]["positive_pct"] - steps["eligible"]["positive_pct"], 4),
    }
    RESULTS.mkdir(parents=True, exist_ok=True)
    summary = {
        "seed": RANDOM_SEED, "sample_size": SAMPLE_SIZE, "test_size": TEST_SIZE,
        "steps": steps,
        "class_distributions": {k: steps[k] for k in
                                ("original_non_neutral", "eligible", "sample", "train", "test")},
        "eligible_vs_sample_proportion_difference": prop,
        "identical_text_leakage": leak,
        "output_file_sizes_bytes": sizes,
        "runtime_seconds": round(time.perf_counter() - t0, 2),
    }
    (RESULTS / "preprocessing_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    manifest = {
        "dataset": {"source_url": URL, "filename": RAW.name,
                    "sha256": raw_sha, "size_bytes": raw_size},
        "code": {"src/preprocess.py_sha256": sha256_file(Path(__file__).resolve()),
                 "note": "Hash is of the file bytes; git line-ending conversion can change it."},
        "sampling": {
            "random_seed": RANDOM_SEED,
            "methodology": (
                "Drop rating 3, blank text, exact duplicate reviews (conflicting-label "
                "groups removed entirely, same-label groups keep lowest source_row), and "
                "rows with empty cleaned body. Titles consisting only of a star rating "
                "('Five Stars', '5 stars!') are excluded from the text. Eligible rows sorted by source_row; "
                "stratified (by label) sample of 50,000 via train_test_split(train_size="
                "50000, random_state=42); stratified 80/20 train/test split of the sample "
                "(random_state=42). No class balancing."),
        },
        "sizes": {"eligible": len(eligible), "sample": len(sample),
                  "train": len(train), "test": len(test),
                  "train_class_counts": {"negative": steps["train"]["negative"],
                                         "positive": steps["train"]["positive"]},
                  "test_class_counts": {"negative": steps["test"]["negative"],
                                        "positive": steps["test"]["positive"]}},
        "output_sha256": hashes,
        "versions": {"python": platform.python_version(), "pandas": pd.__version__,
                     "numpy": np.__version__, "scikit-learn": sklearn.__version__},
    }
    (RESULTS / "split_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True, ensure_ascii=False), encoding="utf-8")

    print("\n=== SUMMARY ===")
    for k in ("original_non_neutral", "eligible", "sample", "train", "test"):
        print(f"{k:22s} {steps[k]}")
    print(f"leakage: {leak['test_rows_with_text_in_train']} test rows "
          f"({leak['test_rows_with_text_in_train_pct']}%) have text in train")
    print(f"sizes: {sizes}")
    print(f"sha256: {hashes}")
    print(f"runtime: {summary['runtime_seconds']}s")


if __name__ == "__main__":
    main()

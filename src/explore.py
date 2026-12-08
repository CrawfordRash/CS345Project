"""Exploration of the raw Amazon 2023 Health_and_Personal_Care reviews.

Writes results/exploration_summary.json and results/exploration_summary.md.
Only reports actual counts; does not modify any data.
"""
import gzip
import hashlib
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "Health_and_Personal_Care.jsonl.gz"
OUT_JSON = ROOT / "results" / "exploration_summary.json"
OUT_MD = ROOT / "results" / "exploration_summary.md"
URL = ("https://mcauleylab.ucsd.edu/public_datasets/data/amazon_2023/raw/"
       "review_categories/Health_and_Personal_Care.jsonl.gz")
REQUIRED = ["rating", "title", "text", "images", "asin", "parent_asin",
            "user_id", "timestamp", "helpful_vote", "verified_purchase"]


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def blank(v):
    """True if value is None or whitespace-only string."""
    return v is None or (isinstance(v, str) and v.strip() == "")


def label_of(rating):
    if rating in (1, 2):
        return 0
    if rating in (4, 5):
        return 1
    return None


def pct(n, d):
    return round(100.0 * n / d, 4) if d else 0.0


def dup_stats(counter_groups):
    """counter_groups: dict key -> count. Returns (groups, surplus)."""
    groups = sum(1 for c in counter_groups.values() if c > 1)
    surplus = sum(c - 1 for c in counter_groups.values() if c > 1)
    return groups, surplus


def main():
    total = 0
    cols = set()
    missing_keys = Counter()
    ratings = Counter()
    miss_title = empty_title = miss_text = empty_text = 0
    full_rows = Counter()
    key5 = {}          # (user,asin,ts,title,text) -> [ratings]
    key3 = Counter()   # (user,asin,text)
    texts = Counter()
    bad_json = 0
    with gzip.open(RAW, "rt", encoding="utf-8") as f:
        for line in f:
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                bad_json += 1
                continue
            total += 1
            cols.update(r.keys())
            for k in REQUIRED:
                if k not in r:
                    missing_keys[k] += 1
            rating = r.get("rating")
            ratings[rating] += 1
            title, text = r.get("title"), r.get("text")
            if title is None:
                miss_title += 1
            elif isinstance(title, str) and title.strip() == "":
                empty_title += 1
            if text is None:
                miss_text += 1
            elif isinstance(text, str) and text.strip() == "":
                empty_text += 1
            full_rows[json.dumps(
                {**r, "images": json.dumps(r.get("images"), sort_keys=True)},
                sort_keys=True)] += 1
            k5 = (r.get("user_id"), r.get("asin"), r.get("timestamp"),
                  title or "", text or "")
            key5.setdefault(k5, []).append(rating)
            key3[(r.get("user_id"), r.get("asin"), text or "")] += 1
            texts[text if text is not None else ""] += 1

    rating_dist = {str(k): v for k, v in sorted(ratings.items(), key=lambda x: str(x[0]))}
    n_pos = sum(ratings[x] for x in (4, 5) if x in ratings)
    n_neg = sum(ratings[x] for x in (1, 2) if x in ratings)
    n_neu = ratings.get(3, 0)
    nonneutral = n_pos + n_neg

    fg, fs = dup_stats(full_rows)
    k5_groups = {k: v for k, v in key5.items() if len(v) > 1}
    k5_surplus = sum(len(v) - 1 for v in k5_groups.values())
    conflict_rating = sum(1 for v in k5_groups.values() if len(set(v)) > 1)
    conflict_label = sum(1 for v in k5_groups.values()
                         if len({label_of(x) for x in v}) > 1)
    k3g, k3s = dup_stats(key3)
    rep_texts = {t: c for t, c in texts.items() if c > 1}
    top10 = [{"text": t[:200], "count": c}
             for t, c in sorted(rep_texts.items(), key=lambda x: -x[1])[:10]]

    summary = {
        "fingerprint": {
            "official_url": URL,
            "filename": RAW.name,
            "file_size_bytes": RAW.stat().st_size,
            "sha256": sha256_file(RAW),
            "total_reviews": total,
            "unparseable_lines": bad_json,
            "columns": sorted(cols),
            "required_columns": REQUIRED,
            "required_columns_missing_counts": dict(missing_keys),
            "required_columns_valid": not missing_keys and bad_json == 0,
        },
        "counts": {
            "rating_distribution": rating_dist,
            "missing_titles_none_or_absent": miss_title,
            "empty_or_whitespace_titles": empty_title,
            "missing_text_none_or_absent": miss_text,
            "empty_or_whitespace_text": empty_text,
            "positive_4_5": n_pos,
            "negative_1_2": n_neg,
            "neutral_3": n_neu,
            "original_non_neutral": {
                "total": nonneutral,
                "negative": n_neg,
                "positive": n_pos,
                "negative_pct": pct(n_neg, nonneutral),
                "positive_pct": pct(n_pos, nonneutral),
            },
        },
        "duplicates": {
            "fully_identical_rows": {"groups": fg, "surplus_rows": fs},
            "exact_duplicate_reviews_key_user_asin_timestamp_title_text": {
                "groups": len(k5_groups),
                "surplus_rows": k5_surplus,
                "groups_with_conflicting_ratings": conflict_rating,
                "groups_with_conflicting_sentiment_labels": conflict_label,
            },
            "looser_key_user_asin_text_ignoring_timestamp_info_only": {
                "groups": k3g, "surplus_rows": k3s,
            },
            "identical_raw_text": {
                "distinct_texts_occurring_more_than_once": len(rep_texts),
                "rows_sharing_text_with_another_row": sum(rep_texts.values()),
            },
            "top10_repeated_texts": top10,
        },
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(summary, indent=2, ensure_ascii=False),
                        encoding="utf-8")
    OUT_MD.write_text(render_md(summary), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False)[:6000])


def render_md(s):
    fp, c, d = s["fingerprint"], s["counts"], s["duplicates"]
    on = c["original_non_neutral"]
    e5 = d["exact_duplicate_reviews_key_user_asin_timestamp_title_text"]
    L = ["# Exploration summary", "",
         "## Dataset fingerprint",
         f"- URL: {fp['official_url']}",
         f"- File: {fp['filename']}",
         f"- Size: {fp['file_size_bytes']:,} bytes",
         f"- SHA256: `{fp['sha256']}`",
         f"- Total reviews: {fp['total_reviews']:,}",
         f"- Columns: {', '.join(fp['columns'])}",
         f"- Required columns valid: {fp['required_columns_valid']}", "",
         "## Rating distribution", "", "| rating | count |", "|---|---|"]
    L += [f"| {k} | {v:,} |" for k, v in c["rating_distribution"].items()]
    L += ["", "## Counts",
          f"- Missing titles (None/absent): {c['missing_titles_none_or_absent']:,}",
          f"- Empty/whitespace titles: {c['empty_or_whitespace_titles']:,}",
          f"- Missing text (None/absent): {c['missing_text_none_or_absent']:,}",
          f"- Empty/whitespace text: {c['empty_or_whitespace_text']:,}",
          f"- Positive (4-5): {c['positive_4_5']:,}",
          f"- Negative (1-2): {c['negative_1_2']:,}",
          f"- Neutral (3): {c['neutral_3']:,}",
          f"- Original non-neutral: {on['total']:,} "
          f"(negative {on['negative']:,} = {on['negative_pct']:.4f}%, "
          f"positive {on['positive']:,} = {on['positive_pct']:.4f}%)", "",
          "## Duplicates",
          f"- Fully identical rows: {d['fully_identical_rows']['groups']:,} groups, "
          f"{d['fully_identical_rows']['surplus_rows']:,} surplus rows",
          f"- Exact duplicate reviews (user_id, asin, timestamp, title, text): "
          f"{e5['groups']:,} groups, {e5['surplus_rows']:,} surplus rows; "
          f"{e5['groups_with_conflicting_ratings']:,} groups with conflicting ratings, "
          f"{e5['groups_with_conflicting_sentiment_labels']:,} with conflicting sentiment labels",
          f"- Looser (user_id, asin, text), info only: "
          f"{d['looser_key_user_asin_text_ignoring_timestamp_info_only']['groups']:,} groups, "
          f"{d['looser_key_user_asin_text_ignoring_timestamp_info_only']['surplus_rows']:,} surplus rows",
          f"- Identical raw text: {d['identical_raw_text']['distinct_texts_occurring_more_than_once']:,} "
          f"distinct texts repeated; {d['identical_raw_text']['rows_sharing_text_with_another_row']:,} rows share text",
          "", "### Top 10 repeated texts", "", "| count | text (first 200 chars) |", "|---|---|"]
    for t in d["top10_repeated_texts"]:
        L.append(f"| {t['count']:,} | {t['text'].replace('|', '/').replace(chr(10), ' ')} |")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    main()

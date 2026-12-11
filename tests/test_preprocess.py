"""Synthetic tests for src/preprocess.py (no real data needed)."""
import gzip
import json

import pandas as pd
import pytest

import preprocess as P


def make_df(rows):
    """rows: list of dicts; missing fields get defaults. source_row auto-assigned."""
    out = []
    for i, r in enumerate(rows):
        d = {"source_row": i, "rating": 5, "title": "t", "text": "some text",
             "user_id": f"u{i}", "asin": f"a{i}", "parent_asin": f"p{i}",
             "timestamp": 1000 + i}
        d.update(r)
        out.append(d)
    return pd.DataFrame(out, columns=P.KEEP_COLS)


def test_label_mapping():
    df = P.add_label(make_df([{"rating": r} for r in (1, 2, 4, 5)]))
    assert df["label"].tolist() == [0, 0, 1, 1]


def test_rating_3_removed():
    df = P.drop_neutral(make_df([{"rating": r} for r in (1, 2, 3, 4, 5, 3)]))
    assert sorted(df["rating"]) == [1, 2, 4, 5]


@pytest.mark.parametrize("bad", [0, 6, 2.5, None])
def test_rating_out_of_range_raises(bad):
    with pytest.raises(ValueError):
        P.drop_neutral(make_df([{"rating": 5}, {"rating": bad}]))


def test_missing_none_whitespace_text_removed():
    df = make_df([{"text": "ok"}, {"text": None}, {"text": ""},
                  {"text": "   \n\t "}, {"text": float("nan")}])
    out = P.drop_missing_text(df)
    assert out["text"].tolist() == ["ok"]


def test_missing_title_is_empty_string_not_none_or_nan():
    df = P.add_label(make_df([{"title": None, "text": "Great stuff"},
                              {"title": float("nan"), "text": "Fine"}]))
    out, _ = P.combine_and_clean(df)
    assert out["clean_text"].tolist() == ["great stuff", "fine"]
    assert not out["clean_text"].str.contains("none|nan").any()
    assert out["title_raw"].tolist() == ["", ""]


def test_title_prepended():
    df = P.add_label(make_df([{"title": "Nice", "text": "Works"}]))
    out, _ = P.combine_and_clean(df)
    assert out["clean_text"].iloc[0] == "nice works"


@pytest.mark.parametrize("raw", [
    "see http://example.com/x?y=1 now", "see https://example.com now",
    "see www.example.com/abc now", "see HTTPS://EXAMPLE.COM now"])
def test_url_removal(raw):
    assert P.clean_text(raw) == "see now"


def test_html_tags_and_entities():
    assert P.clean_text("good<br />stuff &amp; more") == "good stuff & more"
    assert P.clean_text("a &lt;b&gt; c") == "a c"  # unescaped tag is then removed


def test_lowercase_and_whitespace():
    assert P.clean_text("  Hello \n\n  WORLD\t! ") == "hello world !"


def test_negations_preserved():
    out = P.clean_text("I don't like it, not good, never again. isn't wasn't can't won't no")
    for w in ("don't", "not", "never", "isn't", "wasn't", "can't", "won't", "no"):
        assert w in out.split() or w in out


@pytest.mark.parametrize("title", [
    "Five Stars", "One Star", "four stars", "5 stars", "5 Stars!", "Zero stars",
    "No stars", "4.5 stars", " Two Stars. "])
def test_rating_only_title_removed_from_text(title):
    df = P.add_label(make_df([{"title": title, "text": "Works fine"}]))
    out, stats = P.combine_and_clean(df)
    assert out["clean_text"].iloc[0] == "works fine"
    assert out["title_raw"].iloc[0] == title  # original kept for error analysis
    assert stats["rating_only_titles_removed"] == 1


@pytest.mark.parametrize("title", ["5 star product", "Not five stars", "Stars aligned", "Great"])
def test_other_titles_kept(title):
    df = P.add_label(make_df([{"title": title, "text": "Works fine"}]))
    out, stats = P.combine_and_clean(df)
    assert out["clean_text"].iloc[0] == f"{title.lower()} works fine"
    assert stats["rating_only_titles_removed"] == 0


def test_url_only_body_dropped_even_with_title():
    df = P.add_label(make_df([
        {"title": "Great", "text": "https://example.com"},
        {"title": "Great", "text": "<br/>"},
        {"title": "Great", "text": "real review"}]))
    out, stats = P.combine_and_clean(df)
    assert out["text"].tolist() == ["real review"]
    assert stats["empty_cleaned_body"] == 2
    assert stats["empty_cleaned_combined"] <= stats["empty_cleaned_body"]


def dup_row(sr, rating, **kw):
    d = {"source_row": sr, "rating": rating, "user_id": "u", "asin": "a",
         "timestamp": 5, "title": "T", "text": "same text"}
    d.update(kw)
    return d


def test_same_label_duplicates_collapse_to_lowest_source_row():
    df = make_df([dup_row(10, 5), dup_row(3, 4), dup_row(7, 5),
                  {"source_row": 1, "text": "other"}])
    out, stats = P.dedupe_exact(P.add_label(df))
    assert sorted(out["source_row"]) == [1, 3]
    assert stats["duplicate_groups"] == 1
    assert stats["surplus_rows_removed_same_label_groups"] == 2
    assert stats["groups_same_label_different_rating"] == 1
    assert stats["conflicting_label_groups"] == 0


def test_conflicting_label_groups_fully_removed_and_counted():
    df = make_df([dup_row(0, 5), dup_row(1, 1), dup_row(2, 4),            # conflict
                  dup_row(3, 5, user_id="v"), dup_row(4, 5, user_id="v"),  # same label
                  {"source_row": 5, "text": "unique"}])
    out, stats = P.dedupe_exact(P.add_label(df))
    assert sorted(out["source_row"]) == [3, 5]
    assert stats["conflicting_label_groups"] == 1
    assert stats["rows_in_conflicting_label_groups"] == 3
    assert stats["surplus_rows_removed_same_label_groups"] == 1
    assert stats["duplicate_groups"] == 2


def test_missing_title_counts_as_empty_in_duplicate_key():
    df = make_df([dup_row(0, 5, title=None), dup_row(1, 5, title="")])
    out, stats = P.dedupe_exact(P.add_label(df))
    assert len(out) == 1 and stats["duplicate_groups"] == 1


def synthetic_eligible(n=1000, pos_frac=0.8):
    npos = int(n * pos_frac)
    df = make_df([{"rating": 5 if i < npos else 1, "text": f"review {i}"}
                  for i in range(n)])
    df = P.add_label(df)
    df["clean_text"] = df["text"]
    return df.sample(frac=1, random_state=0).reset_index(drop=True)


def test_sample_and_split_sizes_and_stratification():
    el = synthetic_eligible()
    sample, train, test = P.stratified_sample_and_split(el, 500, 42)
    assert (len(sample), len(train), len(test)) == (500, 400, 100)
    for d in (sample, train, test):
        assert set(d["label"]) <= {0, 1}
    assert not set(train["source_row"]) & set(test["source_row"])
    assert set(train["source_row"]) | set(test["source_row"]) == set(sample["source_row"])
    assert abs(sample["label"].sum() - 500 * 0.8) <= 1
    assert abs(train["label"].sum() - 400 * 0.8) <= 1
    assert abs(test["label"].sum() - 100 * 0.8) <= 1


def test_too_few_rows_raises():
    with pytest.raises(ValueError):
        P.stratified_sample_and_split(synthetic_eligible(100), 500, 42)


def test_seed_reproducible_and_different_seed_differs():
    el = synthetic_eligible()
    a = P.stratified_sample_and_split(el, 500, 42)
    b = P.stratified_sample_and_split(el, 500, 42)
    c = P.stratified_sample_and_split(el, 500, 7)
    for x, y in zip(a, b):
        assert x["source_row"].tolist() == y["source_row"].tolist()
    assert a[1]["source_row"].tolist() != c[1]["source_row"].tolist()


def test_prepare_end_to_end_on_tiny_jsonl_gz(tmp_path):
    recs = [
        {"rating": 5.0, "title": "Great", "text": "Love it <br>", "user_id": "u1", "asin": "a", "parent_asin": "p", "timestamp": 1},
        {"rating": 1.0, "title": None, "text": "Terrible, don't buy", "user_id": "u2", "asin": "a", "parent_asin": "p", "timestamp": 2},
        {"rating": 3.0, "title": "Meh", "text": "ok", "user_id": "u3", "asin": "a", "parent_asin": "p", "timestamp": 3},
        {"rating": 4.0, "title": "x", "text": "   ", "user_id": "u4", "asin": "a", "parent_asin": "p", "timestamp": 4},
        {"rating": 4.0, "title": "Fine", "text": "good one", "user_id": "u5", "asin": "a", "parent_asin": "p", "timestamp": 5},
        {"rating": 5.0, "title": "Fine", "text": "good one", "user_id": "u5", "asin": "a", "parent_asin": "p", "timestamp": 5},
    ]
    path = tmp_path / "tiny.jsonl.gz"
    with gzip.open(path, "wt", encoding="utf-8") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")
    raw = P.load_raw(path)
    assert raw["source_row"].tolist() == list(range(6))
    # Too tiny to sample from, so run the steps individually.
    df = P.drop_neutral(raw)
    assert len(df) == 5
    df = P.drop_missing_text(df)
    assert len(df) == 4
    df, dstats = P.dedupe_exact(P.add_label(df))
    assert dstats["surplus_rows_removed_same_label_groups"] == 1
    assert dstats["conflicting_label_groups"] == 0
    eligible, _ = P.combine_and_clean(df)
    assert eligible["clean_text"].tolist() == ["great love it", "terrible, don't buy", "fine good one"]
    with pytest.raises(ValueError):  # fewer rows than the sample size
        P.prepare(raw, sample_size=50, log=lambda *_: None)

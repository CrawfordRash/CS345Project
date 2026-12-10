"""Checks on the real generated files (skipped if they have not been generated)."""
import hashlib
import json
import re
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
RES = ROOT / "results"
PROHIBITED = ["rating", "average_rating", "user_id", "asin", "parent_asin",
              "helpful_vote", "verified_purchase", "timestamp", "title_raw", "text_raw"]


@pytest.fixture(scope="module")
def data():
    needed = [PROC / "train.csv", PROC / "test.csv", PROC / "split_metadata.csv",
              RES / "preprocessing_summary.json", RES / "split_manifest.json"]
    missing = [p.name for p in needed if not p.exists()]
    if missing:
        pytest.skip(f"Generated files missing ({missing}); run src/preprocess.py first.")
    return {
        # keep_default_na=False: reviews like "NA" / "null" are real text, not missing
        "train": pd.read_csv(PROC / "train.csv", keep_default_na=False),
        "test": pd.read_csv(PROC / "test.csv", keep_default_na=False),
        "meta": pd.read_csv(PROC / "split_metadata.csv", keep_default_na=False),
        "summary": json.loads((RES / "preprocessing_summary.json").read_text(encoding="utf-8")),
        "manifest": json.loads((RES / "split_manifest.json").read_text(encoding="utf-8")),
    }


def test_sizes(data):
    assert len(data["train"]) == 40_000
    assert len(data["test"]) == 10_000


def test_columns_exact(data):
    for k in ("train", "test"):
        assert list(data[k].columns) == ["source_row", "text", "label"]


def test_labels_binary(data):
    for k in ("train", "test"):
        assert set(data[k]["label"].unique()) <= {0, 1}


def test_no_null_or_empty_text(data):
    for k in ("train", "test"):
        t = data[k]["text"]
        assert t.notna().all()
        assert (t.astype(str).str.strip() != "").all()


def test_no_source_row_overlap_or_duplicates(data):
    tr, te = data["train"]["source_row"], data["test"]["source_row"]
    assert tr.is_unique and te.is_unique
    assert not set(tr) & set(te)


def test_class_proportions_match_eligible(data):
    el = data["summary"]["class_distributions"]["eligible"]
    frac = el["positive"] / el["total"]
    for k, n in (("train", 40_000), ("test", 10_000)):
        assert abs(int(data[k]["label"].sum()) - n * frac) <= 1.5  # rounding of two stratified splits


def test_metadata_consistency(data):
    meta, tr, te = data["meta"], data["train"], data["test"]
    assert len(meta) == 50_000
    assert set(meta["source_row"]) == set(tr["source_row"]) | set(te["source_row"])
    assert set(meta.loc[meta["split"] == "train", "source_row"]) == set(tr["source_row"])
    assert set(meta.loc[meta["split"] == "test", "source_row"]) == set(te["source_row"])
    assert list(meta.columns) == ["source_row", "split", "rating", "title_raw", "text_raw"]
    assert not (meta["rating"] == 3).any()


def test_rating_label_consistency(data):
    labels = pd.concat([data["train"], data["test"]])[["source_row", "label"]]
    m = data["meta"].merge(labels, on="source_row", validate="one_to_one")
    assert len(m) == 50_000
    assert (m["label"] == (m["rating"] >= 4).astype(int)).all()
    assert m["rating"].isin([1, 2, 4, 5]).all()


def test_no_prohibited_columns_in_model_files(data):
    for k in ("train", "test"):
        assert not set(PROHIBITED) & set(data[k].columns)


def test_manifest_hashes_match(data):
    for name, expected in data["manifest"]["output_sha256"].items():
        assert hashlib.sha256((PROC / name).read_bytes()).hexdigest() == expected, name


def test_no_vectorizer_or_training_code_in_src():
    # Data-preparation scripts only; model training lives in src/train_model.py (Phase 2).
    banned = ["TfidfVectorizer", "CountVectorizer", "LinearSVC"]
    data_prep = ["preprocess.py", "explore.py", "verify_split.py"]
    for f in (ROOT / "src" / name for name in data_prep):
        assert f.exists(), f"{f.name} missing"
        text = f.read_text(encoding="utf-8")
        for b in banned:
            assert b not in text, f"{b} found in {f.name}"
        assert not re.search(r"\.fit\(", text), f".fit( found in {f.name}"

"""Tests for src/error_analysis.py: synthetic helper tests plus checks on the real outputs."""
import json
from pathlib import Path

import pandas as pd
import pytest

import error_analysis as EA

ROOT = Path(__file__).resolve().parents[1]
MIS = ROOT / "results" / "misclassified_reviews.csv"
SUMMARY = ROOT / "results" / "error_analysis_summary.json"
TEST = ROOT / "data" / "processed" / "test.csv"


# ------------------------------------------------------------ synthetic helper tests
def test_error_type():
    assert EA.error_type(0, 1) == "FP"
    assert EA.error_type(1, 0) == "FN"
    assert EA.error_type(0, 0) == "correct"
    assert EA.error_type(1, 1) == "correct"


@pytest.mark.parametrize("n, expected", [(1, "1-5"), (5, "1-5"), (6, "6-20"), (20, "6-20"),
                                         (21, "21-50"), (100, "51-100"), (101, "101+")])
def test_length_bin_edges(n, expected):
    assert EA.length_bin(n) == expected


@pytest.mark.parametrize("score, expected", [(0.0, "low"), (0.4999, "low"), (0.5, "medium"),
                                             (0.9999, "medium"), (1.0, "high"), (3.2, "high")])
def test_confidence_thresholds(score, expected):
    assert EA.confidence_level(score) == expected


def test_negation_whole_words():
    assert EA.has_any_word("there is nothing good", EA.NEGATION_WORDS)
    assert EA.has_any_word("i don't like it", EA.NEGATION_WORDS)
    assert EA.has_any_word("i don’t like it", EA.NEGATION_WORDS)  # curly apostrophe
    assert not EA.has_any_word("a notable product", EA.NEGATION_WORDS)


def test_contrast_whole_words():
    assert EA.has_any_word("good, but it broke", EA.CONTRAST_WORDS)
    assert not EA.has_any_word("peanut butter flavor", EA.CONTRAST_WORDS)


# ------------------------------------------------------------ checks on the committed outputs
# These use only committed files (results/*.csv, *.json), so they run on a fresh clone.
# Expected counts come from results/test_metrics.json, so they stay valid after a retrain.
@pytest.fixture(scope="module")
def outputs():
    missing = [p.name for p in (MIS, SUMMARY, EA.METRICS_PATH) if not p.exists()]
    if missing:
        pytest.skip(f"missing {missing}; run python src/train_model.py and src/error_analysis.py")
    mis = pd.read_csv(MIS, keep_default_na=False)
    summary = json.loads(SUMMARY.read_text(encoding="utf-8"))
    cm = EA.expected_confusion_matrix()
    return mis, summary, cm


def test_misclassified_counts(outputs):
    mis, _, cm = outputs
    assert len(mis) == cm[0][1] + cm[1][0]
    assert (mis["error_type"] == "FP").sum() == cm[0][1]
    assert (mis["error_type"] == "FN").sum() == cm[1][0]


def test_every_row_is_actually_wrong(outputs):
    mis, _, _ = outputs
    assert (mis["label"] != mis["predicted_label"]).all()
    assert ((mis["error_type"] == "FP") == (mis["label"] == 0)).all()
    assert mis["source_row"].is_unique


def test_summary_totals_match_confusion_matrix(outputs):
    _, summary, cm = outputs
    t = summary["totals"]
    assert t["confusion_matrix"] == cm
    assert t["n_test"] == sum(map(sum, cm))
    assert (t["n_FP"], t["n_FN"]) == (cm[0][1], cm[1][0])
    assert t["n_errors"] == cm[0][1] + cm[1][0]


def test_rating_groups_cover_test_set(outputs):
    _, summary, cm = outputs
    by = summary["by_rating"]
    assert sum(v["n_reviews"] for v in by.values()) == sum(map(sum, cm))
    assert sum(v["n_errors"] for v in by.values()) == cm[0][1] + cm[1][0]


def test_within_label_stats_add_up(outputs):
    _, summary, cm = outputs
    wl = summary["within_label"]
    assert wl["negative (label 0)"]["n_reviews"] == sum(cm[0])
    assert wl["positive (label 1)"]["n_reviews"] == sum(cm[1])
    for lab in wl.values():
        for e in lab["flags"].values():
            assert sum(v["n_reviews"] for v in e.values()) == lab["n_reviews"]


def test_source_rows_subset_of_test(outputs):
    # Needs data/processed/test.csv, which is gitignored: run preprocess.py first.
    if not TEST.exists():
        pytest.skip("data/processed/test.csv not found; run python src/preprocess.py")
    mis, _, _ = outputs
    test = pd.read_csv(TEST, keep_default_na=False)
    assert set(mis["source_row"]) <= set(test["source_row"])

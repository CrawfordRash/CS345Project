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


# ------------------------------------------------------------ checks on the real outputs
@pytest.fixture(scope="module")
def outputs():
    if not (MIS.exists() and SUMMARY.exists() and TEST.exists()):
        pytest.skip("error-analysis outputs missing; run python src/error_analysis.py")
    mis = pd.read_csv(MIS, keep_default_na=False)
    summary = json.loads(SUMMARY.read_text(encoding="utf-8"))
    test = pd.read_csv(TEST, keep_default_na=False)
    return mis, summary, test


def test_misclassified_counts(outputs):
    mis, _, _ = outputs
    assert len(mis) == 523
    assert (mis["error_type"] == "FP").sum() == 243
    assert (mis["error_type"] == "FN").sum() == 280


def test_every_row_is_actually_wrong(outputs):
    mis, _, _ = outputs
    assert (mis["label"] != mis["predicted_label"]).all()
    assert ((mis["error_type"] == "FP") == (mis["label"] == 0)).all()


def test_source_rows_subset_of_test(outputs):
    mis, _, test = outputs
    assert set(mis["source_row"]) <= set(test["source_row"])
    assert mis["source_row"].is_unique


def test_summary_totals_match_confusion_matrix(outputs):
    _, summary, _ = outputs
    t = summary["totals"]
    assert t["confusion_matrix"] == EA.EXPECTED_CM
    assert (t["n_test"], t["n_errors"], t["n_FP"], t["n_FN"]) == (10000, 523, 243, 280)


def test_rating_groups_cover_test_set(outputs):
    _, summary, _ = outputs
    by = summary["by_rating"]
    assert sum(v["n_reviews"] for v in by.values()) == 10000
    assert sum(v["n_errors"] for v in by.values()) == 523

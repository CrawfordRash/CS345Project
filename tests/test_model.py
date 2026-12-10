"""Quick checks on the Phase 2 model outputs (skipped if src/train_model.py has not been run)."""
import json
from pathlib import Path

import pandas as pd
import pytest
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from train_model import build_pipeline

ROOT = Path(__file__).resolve().parents[1]
PRED = ROOT / "results" / "test_predictions.csv"
TEST = ROOT / "data" / "processed" / "test.csv"
METRICS = ROOT / "results" / "test_metrics.json"


@pytest.fixture(scope="module")
def preds():
    if not (PRED.exists() and TEST.exists()):
        pytest.skip("Run src/preprocess.py and src/train_model.py first.")
    return pd.read_csv(PRED, keep_default_na=False), pd.read_csv(TEST, keep_default_na=False)


def test_vectorizer_inside_pipeline():
    pipe = build_pipeline()
    assert isinstance(pipe, Pipeline)
    assert [name for name, _ in pipe.steps] == ["tfidf", "svc"]
    assert isinstance(pipe.named_steps["tfidf"], TfidfVectorizer)
    assert isinstance(pipe.named_steps["svc"], LinearSVC)
    assert pipe.named_steps["svc"].random_state == 42


def test_prediction_file_shape_and_columns(preds):
    p, _ = preds
    assert len(p) == 10_000
    assert list(p.columns) == ["source_row", "label", "predicted_label", "decision_score"]


def test_predictions_are_binary(preds):
    p, _ = preds
    assert set(p["predicted_label"].unique()) <= {0, 1}


def test_source_rows_and_labels_match_test_csv(preds):
    p, t = preds
    assert p["source_row"].tolist() == t["source_row"].tolist()
    assert p["label"].tolist() == t["label"].tolist()


def test_decision_score_agrees_with_prediction(preds):
    # LinearSVC predicts class 1 when decision_function > 0.
    p, _ = preds
    assert ((p["decision_score"] > 0).astype(int) == p["predicted_label"]).all()


def test_saved_accuracy_matches_prediction_file(preds):
    p, _ = preds
    acc = (p["label"] == p["predicted_label"]).mean()
    assert json.loads(METRICS.read_text(encoding="utf-8"))["accuracy"] == round(acc, 4)

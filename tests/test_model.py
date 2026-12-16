"""Checks on the Phase 2 model code and outputs.

Unit tests always run. Output checks are skipped if src/train_model.py has not been run.
"""
import json
from pathlib import Path

import pandas as pd
import pytest
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import ParameterGrid
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

import train_model as TM

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
PRED = RES / "test_predictions.csv"
TEST = ROOT / "data" / "processed" / "test.csv"
METRICS = RES / "test_metrics.json"
BEST = RES / "best_params.json"
COMPARISON = RES / "model_comparison.csv"
COMPARISON_MD = RES / "model_comparison.md"
HYP_RESULT = RES / "hypothesis_result.json"
MODELS = ["majority_class", "logistic_regression", "untuned_linear_svc", "tuned_linear_svc"]


# ------------------------------------------------------------------ unit tests (no data needed)
def test_vectorizer_inside_pipeline():
    pipe = TM.build_pipeline()
    assert isinstance(pipe, Pipeline)
    assert [name for name, _ in pipe.steps] == ["vect", "svc"]
    assert isinstance(pipe.named_steps["vect"], TfidfVectorizer)
    assert isinstance(pipe.named_steps["svc"], LinearSVC)
    assert pipe.named_steps["svc"].random_state == 42


def test_param_grid_covers_instructor_points():
    tfidf, count = TM.PARAM_GRID
    assert [type(v) for v in tfidf["vect"]] == [TfidfVectorizer]
    assert [type(v) for v in count["vect"]] == [CountVectorizer]
    assert "vect__sublinear_tf" in tfidf and "vect__sublinear_tf" not in count  # TF-IDF only
    for g in (tfidf, count):
        assert g["vect__stop_words"] == [None, "english"]  # None keeps negations like "not"
        assert g["vect__max_df"] == [1.0, 0.9]


def test_grid_size_is_reasonable():
    assert len(ParameterGrid(TM.PARAM_GRID)) == 288
    assert len(ParameterGrid(TM.PARAM_GRID)) <= 300


def test_every_grid_config_is_valid():
    # Every combination must be settable on the pipeline (e.g. no sublinear_tf on CountVectorizer).
    for params in ParameterGrid(TM.PARAM_GRID):
        TM.build_pipeline().set_params(**params)


@pytest.mark.parametrize("vect", [TfidfVectorizer(), CountVectorizer()])
def test_pipeline_fits_with_either_vectorizer(vect):
    X = ["great product love it", "terrible broke fast", "works well", "not good at all"] * 5
    y = [1, 0, 1, 0] * 5
    pipe = TM.build_pipeline().set_params(vect=vect, vect__stop_words="english", vect__max_df=0.9)
    assert list(pipe.fit(X, y).predict(X)) == y


def test_baselines_are_untuned_defaults():
    b = TM.build_baselines()
    assert list(b) == MODELS[:3]
    assert isinstance(b["majority_class"], DummyClassifier)
    assert b["majority_class"].strategy == "most_frequent"
    lr = b["logistic_regression"]
    assert isinstance(lr.steps[-1][1], LogisticRegression) and lr.steps[-1][1].max_iter == 1000
    assert lr.steps[0][1].get_params() == TfidfVectorizer().get_params()
    svc = b["untuned_linear_svc"]
    assert svc.named_steps["vect"].get_params() == TfidfVectorizer().get_params()
    assert svc.named_steps["svc"].get_params() == LinearSVC(random_state=42).get_params()


def test_cv_folds_identical_for_all_models():
    y = [0] * 20 + [1] * 80
    a, b = list(TM.make_cv().split(y, y)), list(TM.make_cv().split(y, y))
    assert all((x[1] == z[1]).all() for x, z in zip(a, b))


@pytest.mark.parametrize("untuned, tuned, held, word", [
    (0.90, 0.92, True, "Held"), (0.90, 0.93, True, "Held"), (0.90, 0.925, True, "Held"),
    (0.90, 0.91, False, "less"), (0.90, 0.94, False, "more"), (0.90, 0.89, False, "did not improve")])
def test_check_hypothesis(untuned, tuned, held, word):
    out = TM.check_hypothesis(untuned, tuned, 2.0, 3.0)
    assert out["held"] is held
    assert word in out["verdict"]
    assert out["observed_gain_points"] == round((tuned - untuned) * 100, 2)


def test_param_str():
    assert TM.param_str(TfidfVectorizer()) == "TfidfVectorizer"
    assert TM.param_str(None) == "None"
    assert TM.param_str((1, 2)) == "(1, 2)"
    assert TM.json_value(None) is None and TM.json_value((1, 2)) == [1, 2]


# ------------------------------------------------------------------ checks on the generated outputs
@pytest.fixture(scope="module")
def preds():
    if not (PRED.exists() and TEST.exists()):
        pytest.skip("Run src/preprocess.py and src/train_model.py first.")
    return pd.read_csv(PRED, keep_default_na=False), pd.read_csv(TEST, keep_default_na=False)


@pytest.fixture(scope="module")
def outputs():
    missing = [p.name for p in (METRICS, BEST, COMPARISON, COMPARISON_MD, HYP_RESULT) if not p.exists()]
    if missing:
        pytest.skip(f"missing {missing}; run python src/train_model.py")
    return {"metrics": json.loads(METRICS.read_text(encoding="utf-8")),
            "best": json.loads(BEST.read_text(encoding="utf-8")),
            "table": pd.read_csv(COMPARISON).set_index("model"),
            "md": COMPARISON_MD.read_text(encoding="utf-8"),
            "hyp": json.loads(HYP_RESULT.read_text(encoding="utf-8"))}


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


def test_test_metrics_keeps_its_keys(outputs):
    # src/error_analysis.py and older code read these keys.
    m = outputs["metrics"]
    for k in ("accuracy", "per_class", "macro_avg", "weighted_avg", "confusion_matrix", "n_test",
              "classification_report"):
        assert k in m
    assert m["confusion_matrix"]["counts"] and m["n_test"] == 10_000


def test_outputs_come_from_current_grid(outputs):
    best = outputs["best"]
    assert best["n_configurations"] == len(ParameterGrid(TM.PARAM_GRID))
    assert len(pd.read_csv(RES / "cv_results.csv")) == best["n_configurations"]
    assert set(best["best_params"]) <= set(TM.PARAM_NAMES)


def test_comparison_table(outputs):
    t = outputs["table"]
    assert list(t.index) == MODELS
    assert list(t.columns) == ["cv_macro_f1_mean", "cv_macro_f1_std", "test_accuracy",
                               "test_macro_f1", "test_negative_f1"]
    assert ((t >= 0) & (t <= 1)).all().all()


def test_comparison_matches_other_outputs(outputs):
    t, m, best = outputs["table"], outputs["metrics"], outputs["best"]
    tuned = t.loc["tuned_linear_svc"]
    assert tuned["test_accuracy"] == m["accuracy"]
    assert tuned["test_macro_f1"] == m["macro_avg"]["f1"]
    assert tuned["test_negative_f1"] == m["per_class"]["0_negative"]["f1"]
    assert tuned["cv_macro_f1_mean"] == best["best_cv_macro_f1"]
    assert t.loc["untuned_linear_svc", "cv_macro_f1_mean"] == best["baseline"]["cv_macro_f1"]


def test_majority_baseline_predicts_only_positive(outputs, preds):
    _, test = preds
    maj = outputs["table"].loc["majority_class"]
    assert maj["test_accuracy"] == round((test["label"] == 1).mean(), 4)
    assert maj["test_negative_f1"] == 0


def test_hypothesis_result_consistent(outputs):
    h, t = outputs["hyp"], outputs["table"]
    assert h["untuned_test_macro_f1"] == t.loc["untuned_linear_svc", "test_macro_f1"]
    assert h["tuned_test_macro_f1"] == t.loc["tuned_linear_svc", "test_macro_f1"]
    assert abs(h["observed_gain_points"] - 100 * (h["tuned_test_macro_f1"] - h["untuned_test_macro_f1"])) < 0.01
    assert h["held"] == (h["min_gain_points"] <= h["observed_gain_points"] <= h["max_gain_points"])
    assert (RES / "hypothesis.md").exists()


def test_classification_report_saved_for_every_model(outputs):
    md = outputs["md"]
    for key in MODELS:
        assert f"### {TM.MODEL_LABELS[key]}" in md
    assert md.count("macro avg") == len(MODELS)

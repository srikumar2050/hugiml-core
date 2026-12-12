from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from scipy import sparse
from sklearn.datasets import make_classification
from sklearn.metrics import log_loss

from hugiml import HUGIMLClassifier
from hugiml import rpte_bounded_lookahead_leafwise as rpte
from hugiml.causal import CausalHUGClassifier
from hugiml.causal_evaluation import t_hug_rpte_frame
from hugiml.exceptions import HUGIMLValidationError
from hugiml.serialization import load_model, save_model


@pytest.fixture(scope="module")
def classification_data():
    X, y = make_classification(
        n_samples=260,
        n_features=6,
        n_informative=4,
        class_sep=1.8,
        random_state=7,
    )
    return pd.DataFrame(X, columns=list("abcdef")), y


@pytest.mark.parametrize("validation_source", ["private_stratified_holdout", "rotating_fold"])
def test_rpte_keeps_the_selected_prefix(classification_data, monkeypatch, validation_source):
    X, y = classification_data
    monkeypatch.setattr(rpte, "RPTE_EARLY_STOPPING_MAX_ESTIMATORS", 4)
    model = rpte.LeafWiseBoundedLookaheadRPTEFeatureLR(
        n_estimators=3,
        depth=2,
        min_samples_leaf=5,
        enable_lookahead=False,
        early_stopping=True,
        random_state=3,
        reserve_raw_features=False,
    )
    train, valid = X.iloc[:200].to_numpy(), X.iloc[200:].to_numpy()
    if validation_source == "rotating_fold":
        model._fit_with_supplied_validation(train, y[:200], valid, y[200:])
    else:
        model.fit(train, y[:200])
    history = model.early_stopping_evaluated_estimators_
    assert model.early_stopping_validation_source_ == validation_source
    assert model.rpte_staged_growth_used_
    assert len(history) > 1
    assert model.n_estimators_ == model._feature_extractor_tree_count(model.fe_)
    assert model.n_estimators_ in {entry["n_estimators"] for entry in history}
    assert (
        model.early_stopping_best_loss_
        <= min(entry["validation_log_loss"] for entry in history) + 1e-4
    )
    probabilities = model.predict_proba(valid)
    np.testing.assert_allclose(probabilities.sum(axis=1), 1)
    assert np.isfinite(log_loss(y[200:], probabilities))


@pytest.mark.parametrize("enable_lookahead", [False, True])
def test_rpte_monitor_only_finalizes_to_logistic_predictions(
    classification_data, monkeypatch, enable_lookahead
):
    X, y = classification_data
    monkeypatch.setattr(rpte, "RPTE_EARLY_STOPPING_MAX_ESTIMATORS", 3)
    model = rpte.LeafWiseBoundedLookaheadRPTEFeatureLR(
        n_estimators=2,
        depth=2,
        min_samples_leaf=5,
        enable_lookahead=enable_lookahead,
        early_stopping=True,
        random_state=3,
        reserve_raw_features=False,
        use_statistical_acceptance=False,
        min_tree_residual_gain=0.0,
    )
    model._fast_tune_monitor_only = True
    train, valid = sparse.csr_matrix(X.iloc[:200]), sparse.csr_matrix(X.iloc[200:])
    model._fit_with_supplied_validation(train, y[:200], valid, y[200:])
    assert model.early_stopping_used_
    np.testing.assert_allclose(model.predict_proba(valid).sum(axis=1), 1)
    model._finalize_fast_tune_monitor()
    assert not hasattr(model, "_fast_tune_final_X_")
    p = model.predict_proba(valid)
    np.testing.assert_allclose(p, model.logistic_.predict_proba(model._final_lr_matrix(valid)))
    assert model.rpte_staged_growth_used_


def test_rpte_falls_back_without_enough_rows_per_class(classification_data):
    X, _ = classification_data
    y = np.r_[np.zeros(39, dtype=int), 1]
    model = rpte.LeafWiseBoundedLookaheadRPTEFeatureLR(
        n_estimators=2, early_stopping=True, enable_lookahead=False
    ).fit(X.iloc[:40].to_numpy(), y)
    assert not model.early_stopping_used_
    assert model.early_stopping_fallback_reason_ == "smallest_class_has_fewer_than_two_samples"
    np.testing.assert_allclose(model.predict_proba(X.iloc[:5].to_numpy()).sum(axis=1), 1)


@pytest.mark.parametrize(
    ("X_val", "y_val", "message"),
    [
        (np.zeros((2, 6)), [0], "different row counts"),
        (np.zeros((2, 5)), [0, 1], "feature counts differ"),
        (np.zeros((0, 6)), [], "data is empty"),
        (np.zeros((2, 6)), [0, 2], "absent from training"),
    ],
)
def test_rpte_rejects_invalid_supplied_validation(classification_data, X_val, y_val, message):
    X, y = classification_data
    model = rpte.LeafWiseBoundedLookaheadRPTEFeatureLR(early_stopping=True)
    with pytest.raises(ValueError, match=message):
        model._fit_with_supplied_validation(X.to_numpy(), y, X_val, y_val)


@pytest.mark.parametrize(
    "scoring", ["neg_log_loss", "accuracy", "balanced_accuracy", "f1_weighted"]
)
def test_standard_grid_tuning_matches_direct_fit(classification_data, scoring):
    X, y = classification_data
    grid = {"L": [1], "topK": [10, 15]}
    params = {
        "B": 5,
        "adaptive_binning": False,
        "n_jobs": 1,
        "adaptive_binning_sample_random_state": 11,
    }
    fit = HUGIMLClassifier.tune(
        X,
        y,
        cv=2,
        scoring=scoring,
        param_grid=grid,
        base_params=params,
        use_fast_path=False,
        random_state=5,
    )
    direct = HUGIMLClassifier(**{**params, **fit.best_params_}).fit(X, y)
    assert not fit.fast_path_used_
    assert np.isfinite(fit.best_score_)
    np.testing.assert_allclose(fit.best_estimator_.predict_proba(X), direct.predict_proba(X))


def test_standard_grid_reports_candidate_failure(classification_data):
    X, y = classification_data
    with pytest.raises(HUGIMLValidationError, match="All tune candidates failed.*lr_solver"):
        HUGIMLClassifier.tune(
            X,
            y,
            cv=2,
            use_fast_path=False,
            param_grid={"lr_solver": ["unsupported"]},
            base_params={"adaptive_binning": False, "n_jobs": 1},
        )


@pytest.mark.parametrize("method", ["sigmoid", "isotonic"])
def test_causal_calibration_keeps_shared_vocabulary(classification_data, method):
    X, y = classification_data
    X = X.assign(treatment=np.arange(len(X)) % 2)
    model = CausalHUGClassifier(
        treatment="treatment",
        calibration=method,
        param_grid={"L": [1], "topK": [8], "feature_mode": ["original_plus_patterns"]},
        hug_base_params={"n_jobs": 1, "augmented_pair_transforms": False},
        min_arm_rows=35,
    ).fit(X, y)
    p0, p1 = model.predict_potential_outcomes(X.iloc[:20])
    assert set(model.models_) == {0, 1}
    assert all(value is not None for value in model.calibrators_.values())
    assert np.all((p0 >= 0) & (p0 <= 1))
    assert np.all((p1 >= 0) & (p1 <= 1))
    np.testing.assert_allclose(model.cate(X.iloc[:20]), p1 - p0)
    assert model.ate(X.iloc[:20]) == pytest.approx(np.mean(p1 - p0))
    assert not model.vocabulary_frame().empty
    assert isinstance(model.pattern_comparison(), pd.DataFrame)


def test_causal_rpte_evidence_labels_arms_and_formats_conditions():
    class Arm:
        def rpte_rule_table(self):
            return [
                {
                    "term_role": "tree_leaf",
                    "raw_conditions": ["x > 1", "z <= 2"],
                    "raw_sources": ["x", "z"],
                    "final_logistic_coefficient": 1.25,
                }
            ]

    analysis = {
        "results": {"T-HUG": SimpleNamespace(model=SimpleNamespace(models_={0: Arm(), 1: Arm()}))}
    }
    result = t_hug_rpte_frame(analysis)
    assert result["Group"].tolist() == ["Control", "Treatment"]
    assert result["raw_conditions"].tolist() == ["x > 1 AND z <= 2"] * 2
    assert result["raw_sources"].tolist() == ["x, z"] * 2


def test_rpte_early_stopping_archive_preserves_predictions(
    classification_data, monkeypatch, tmp_path
):
    X, y = classification_data
    monkeypatch.setattr(rpte, "RPTE_EARLY_STOPPING_MAX_ESTIMATORS", 3)
    rpte_head = rpte.LeafWiseBoundedLookaheadRPTEFeatureLR(
        min_samples_leaf=5,
        early_stopping=True,
        enable_lookahead=False,
        reserve_raw_features=False,
        random_state=11,
    )
    model = HUGIMLClassifier(
        B=5,
        L=1,
        topK=12,
        adaptive_binning=False,
        feature_mode="original_plus_patterns",
        base_estimator=rpte_head,
        n_jobs=1,
    ).fit(X, y)
    path = tmp_path / "early-stop.hugiml"
    save_model(model, path)
    restored = load_model(path)
    assert restored.model_.named_steps["clf"].early_stopping_used_
    np.testing.assert_allclose(
        restored.predict_proba(X), model.predict_proba(X), rtol=3e-6, atol=1e-7
    )


@pytest.mark.parametrize("no_open", [False, True])
def test_causal_launcher_passes_network_options(monkeypatch, capsys, no_open):
    import sys
    from unittest.mock import Mock

    from hugiml.causal_dashboard import launcher

    app = SimpleNamespace(run=Mock())
    create_app = Mock(return_value=app)
    monkeypatch.setitem(
        sys.modules, "hugiml.causal_dashboard.dash_app", SimpleNamespace(create_app=create_app)
    )
    thread = Mock()
    monkeypatch.setattr(launcher, "threading", SimpleNamespace(Thread=thread))
    args = ["--host", "127.0.0.1", "--port", "8123", "--debug"]
    assert launcher.main(args + (["--no-open"] if no_open else [])) == 0
    create_app.assert_called_once_with(True)
    app.run.assert_called_once_with(host="127.0.0.1", port=8123, debug=True, use_reloader=False)
    assert "http://localhost:8123/" in capsys.readouterr().out
    if no_open:
        thread.assert_not_called()
    else:
        thread.return_value.start.assert_called_once_with()


def test_causal_launcher_opens_browser_only_after_retry(monkeypatch):
    from contextlib import nullcontext
    from unittest.mock import Mock

    from hugiml.causal_dashboard import launcher

    connect = Mock(side_effect=[OSError("starting"), nullcontext()])
    sleep = Mock()
    browser = Mock()
    monkeypatch.setattr(launcher, "socket", SimpleNamespace(create_connection=connect))
    monkeypatch.setattr(launcher, "time", SimpleNamespace(sleep=sleep))
    monkeypatch.setattr(launcher, "sys", SimpleNamespace(platform="linux"))
    monkeypatch.setattr(launcher, "webbrowser", SimpleNamespace(open_new_tab=browser))
    launcher._open_when_ready("::", 8123, "http://localhost:8123/")
    assert connect.call_count == 2
    connect.assert_called_with(("127.0.0.1", 8123), timeout=0.25)
    sleep.assert_called_once_with(0.2)
    browser.assert_called_once_with("http://localhost:8123/")


def test_causal_launcher_reports_missing_extra(monkeypatch, capsys):
    import builtins

    from hugiml.causal_dashboard import launcher

    real_import = builtins.__import__

    def missing_dash(name, *args, **kwargs):
        if name == "dash_app":
            raise ModuleNotFoundError("missing dash", name="dash")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", missing_dash)
    with pytest.raises(SystemExit) as error:
        launcher.main(["--no-open"])
    assert error.value.code == 2
    assert "hugiml-core[causal-dashboard]" in capsys.readouterr().err


@pytest.mark.parametrize("with_partner", [False, True])
def test_python_pair_binning_picks_predictive_edges(with_partner):
    rng = np.random.default_rng(9)
    x, z = rng.normal(size=(2, 250))
    labels = ((x > 0) ^ (z > 0)).astype(int) if with_partner else (x > 0).astype(int)
    partner_values = [("mostly_missing", np.full_like(z, np.nan)), ("z", z)] if with_partner else []
    model = HUGIMLClassifier()
    chosen, scores, evidence = model._select_pair_aware_adaptive_b(
        "x",
        x,
        partner_values,
        labels,
        2,
        [2, 4, 8, 10],
        0.1,
    )
    assert evidence["mode"] == ("pair_aware" if with_partner else "marginal")
    assert evidence["chosen_b"] == chosen
    assert evidence["score"] == scores[chosen]
    assert evidence["score"] > 0
    if with_partner:
        assert evidence["partner"] == "z"
        assert 10 not in scores


def test_python_pair_binning_reports_insufficient_finite_values():
    model = HUGIMLClassifier()
    chosen, scores, evidence = model._select_pair_aware_adaptive_b(
        "x",
        np.array([np.nan, 1.0]),
        [],
        np.array([0, 1]),
        2,
        [2, 4, 8],
        0.1,
    )
    assert chosen == 4 and scores == {2: 0.0, 4: 0.0, 8: 0.0}
    assert evidence["mode"] == "insufficient_finite_values"


def test_prediction_budget_returns_uniform_only_for_unfinished_rows(
    classification_data, monkeypatch
):
    from unittest.mock import Mock

    from hugiml import _classifier_training

    X, y = classification_data
    model = HUGIMLClassifier(B=5, L=1, topK=12, n_jobs=1, adaptive_binning=False).fit(X, y)
    expected = model.predict_proba(X.iloc[:100])
    model.max_predict_ms = 3
    model.monitor = SimpleNamespace(record=Mock())
    stamps = iter([10.0, 10.001, 10.004, 10.005])
    monkeypatch.setattr(
        _classifier_training, "time", SimpleNamespace(perf_counter=lambda: next(stamps))
    )
    with pytest.warns(UserWarning, match="after 100/260 rows"):
        actual = model.predict_proba(X)
    np.testing.assert_allclose(actual[:100], expected)
    np.testing.assert_allclose(actual[100:], 0.5)
    np.testing.assert_allclose(model.monitor.record.call_args.args[0], expected)


@pytest.mark.parametrize("policy", ["allow", "raise"])
def test_native_memory_error_is_audited_at_requested_policy(
    classification_data, monkeypatch, policy
):
    from hugiml import _classifier_training
    from hugiml.exceptions import HUGIMLDegradedWarning, HUGIMLMemoryError

    X, y = classification_data
    core = _classifier_training._core
    original = core.mine_patterns
    calls = []

    def fail_once(*args, **kwargs):
        calls.append(1)
        if len(calls) == 1:
            raise RuntimeError("native memory budget exhausted")
        return original(*args, **kwargs)

    monkeypatch.setattr(core, "mine_patterns", fail_once)
    model = HUGIMLClassifier(
        B=5,
        L=2,
        topK=12,
        adaptive_binning=False,
        use_hotpath=False,
        mining_degradation_policy=policy,
        n_jobs=1,
    )
    if policy == "raise":
        with pytest.raises(HUGIMLMemoryError, match="memory pressure"):
            model.fit(X, y)
    else:
        with pytest.warns(HUGIMLDegradedWarning, match="memory pressure"):
            model.fit(X, y)
        assert model.mining_audit_log_[1]["label"] == "K//2"
        assert len(calls) == 2
    assert model.mining_audit_log_[0]["status"] == "cpp_memory_error"


@pytest.mark.parametrize("strategy", ["smote", "random_oversample", "random_undersample"])
def test_imbalanced_pipeline_resamples_only_after_mining(classification_data, strategy):
    pytest.importorskip("imblearn")
    from hugiml.multiclass import make_imbalanced_pipeline

    X, y = classification_data
    selected = np.r_[np.flatnonzero(y == 0), np.flatnonzero(y == 1)[:20]]
    params = {"B": 5, "L": 1, "topK": 12, "n_jobs": 1}
    direct = HUGIMLClassifier(**params).fit(X.iloc[selected], y[selected])
    model = make_imbalanced_pipeline(HUGIMLClassifier(**params), strategy=strategy)
    model.fit(X.iloc[selected], y[selected])
    assert model.get_hug_features() == direct.get_hug_features()
    assert model.predict(X.iloc[:10]).shape == (10,)
    np.testing.assert_allclose(model.predict_proba(X.iloc[:10]).sum(axis=1), 1)


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"treatment": "y"}, "different"),
        ({"covariates": []}, "at least one"),
        ({"covariates": ["x", "x"]}, "unique"),
        ({"covariates": ["unknown"]}, "Missing"),
        ({"covariates": ["t"]}, "cannot appear"),
        ({"covariates": ["empty"]}, "no observed values"),
        ({"baselines": ["unsupported"]}, "Unknown baselines"),
        ({"test_size": 0}, "test_size"),
        ({"selection_scoring": "accuracy"}, "selection scoring"),
        ({"hug_grid": "unknown"}, "Dashboard HUG grid"),
    ],
)
def test_causal_analysis_validates_adjustment_before_fit(overrides, message):
    from hugiml.causal_evaluation import fit_analysis

    frame = pd.DataFrame({"t": [0, 1, 0, 1], "y": [0, 1, 1, 0], "x": [1, 3, 2, 4], "empty": np.nan})
    args = {"treatment": "t", "outcome": "y", "covariates": ["x"], **overrides}
    with pytest.raises(ValueError, match=message):
        fit_analysis(frame, **args)


@pytest.mark.parametrize("sparse_matrix", [False, True])
def test_rulefit_counts_only_reached_active_rules(sparse_matrix):
    from hugiml.compute_complexity import get_complexity_report, get_instance_inspection_units

    rows = [
        {"rule": "x", "type": "linear", "coef": 1.0},
        {"rule": "x >= 2 & z < 3", "type": "rule", "coef": 1.0},
        {"rule": "z == 3", "type": "rule", "coef": 0.0},
        {"rule": "x != 2", "type": "rule", "coef": -1.0},
    ]

    class RuleFit:
        feature_names = ["x", "z"]

        def get_rules(self):
            return rows

        def transform(self, X):
            x, z = X.to_numpy().T
            result = np.column_stack([(x >= 2) & (z < 3), z == 3, x != 2])
            return sparse.csr_matrix(result) if sparse_matrix else result

    X = pd.DataFrame({"x": [1, 2, 3], "z": [0, 1, 3]})
    model = RuleFit()
    assert get_complexity_report(model)["model_units"]["value"] == 3
    np.testing.assert_array_equal(get_instance_inspection_units(model, X), [2, 3, 2])
    model.transform = None
    np.testing.assert_array_equal(get_instance_inspection_units(model, X), [2, 3, 2])
    np.testing.assert_array_equal(get_instance_inspection_units(model, X.to_numpy()), [2, 3, 2])


@pytest.mark.parametrize(
    ("params", "message"),
    [
        ({"B": 1.5}, "B must be int"),
        ({"G": [0.1]}, "G must be numeric"),
        ({"lr_solver": "unknown"}, "lr_solver must be one of"),
        ({"dense_downstream_max_width": True}, "must be an int"),
        ({"dense_downstream_max_width": -1}, "must be >= 0"),
        ({"execution_mode": "unknown"}, "execution_mode must be either"),
        ({"mining_degradation_policy": "unknown"}, "must be either"),
        ({"allCols": [[]]}, "both be supplied"),
        ({"allCols": [[]], "origColumns": ["a"]}, "allCols must be"),
        ({"adaptive_binning": 1}, "adaptive_binning must be bool"),
        ({"b_candidates": [1]}, "b_candidates must be"),
        ({"min_marginal_gain_ratio": "0.5"}, "must be numeric"),
        ({"min_marginal_gain_ratio": 1}, "must be in"),
        ({"adaptive_binning_sample_frac": True}, "must be False or a float"),
        ({"adaptive_binning_sample_frac": "0.5"}, "must be False or a float"),
        ({"adaptive_binning_sample_frac": 0}, "must be in"),
        ({"adaptive_binning_sample_random_state": True}, "must be an int"),
        ({"feature_mode": "unknown"}, "feature_mode must be"),
        ({"lr_source_policy": "unknown"}, "lr_source_policy must be"),
        ({"augmented_pair_transforms": 1}, "must be bool"),
        ({"topk_budget_strict": 1}, "must be bool"),
        ({"augmented_pair_mode": "unknown"}, "augmented_pair_mode must be"),
        ({"augmented_pair_max_features": "2"}, "must be int or None"),
        ({"augmented_pair_max_features": 1}, "must be >= 2"),
        ({"aug_feature_size": 2.5}, "must be int"),
        ({"aug_feature_size": 1}, "must be >= 2"),
        ({"ii_partner_size": "2"}, "must be int or None"),
        ({"ii_partner_size": 1}, "must be >= 2"),
        ({"augmented_pair_mode": "marginal_ig", "max_pair_features": "2"}, "must be int"),
        ({"augmented_pair_mode": "marginal_ig", "max_pair_features": 1}, "must be >= 2"),
        ({"interaction_relaxed_mining": 1}, "must be bool"),
        ({"interaction_relaxed_mining": True, "L": 0}, "requires L="),
        ({"interaction_relaxed_feature_size": "2"}, "must be int"),
        ({"interaction_relaxed_feature_size": 1}, "must be >= 2"),
    ],
)
def test_fit_rejects_invalid_configuration(classification_data, params, message):
    from hugiml.exceptions import HUGIMLParamError

    with pytest.raises(HUGIMLParamError, match=message):
        HUGIMLClassifier(**params).fit(*classification_data)


@pytest.mark.parametrize("policy", ["allow", "raise"])
@pytest.mark.parametrize("expired_before_call", [False, True])
def test_mining_deadline_audit(monkeypatch, policy, expired_before_call):
    from unittest.mock import Mock

    from hugiml import _classifier_training
    from hugiml.exceptions import HUGIMLDegradedWarning, HUGIMLTimeoutError

    model = HUGIMLClassifier(L=2, mining_degradation_policy=policy)
    model.td_ = object()
    y = np.array([0, 1])
    pattern = object()
    native_mine = Mock(return_value=[pattern])
    monkeypatch.setattr(_classifier_training._core, "mine_patterns", native_mine)
    timeline = [12.0, 13.0, 14.0] if expired_before_call else [8.0, 9.0, 12.0]
    stamps = iter(timeline)
    monkeypatch.setattr(
        _classifier_training, "time", SimpleNamespace(perf_counter=lambda: next(stamps))
    )
    if policy == "raise":
        with pytest.raises(HUGIMLTimeoutError, match="deadline"):
            model._mine_with_fallback(y, 2, 12, deadline=10.0)
    else:
        with pytest.warns(HUGIMLDegradedWarning, match="deadline"):
            assert model._mine_with_fallback(y, 2, 12, deadline=10.0) == [pattern]
    expected = "deadline_exhausted_before_attempt" if expired_before_call else "ok_timeout_partial"
    assert model.mining_audit_log_[0]["status"] == expected
    if expired_before_call and policy == "raise":
        native_mine.assert_not_called()
    else:
        assert native_mine.call_args.args[3:] == (
            (3, 1, 0.0, 5.0) if expired_before_call else (12, 2, model.G, 2.0)
        )


def test_causal_dashboard_runs_uploaded_study(classification_data, monkeypatch):
    from base64 import b64encode
    from collections import OrderedDict

    dash = pytest.importorskip("dash")
    pytest.importorskip("dash_bootstrap_components")
    from hugiml.causal_dashboard import dash_app

    app = dash_app.create_app()
    callbacks = {
        entry["callback"].__wrapped__.__name__: entry["callback"].__wrapped__
        for entry in app.callback_map.values()
    }
    monkeypatch.setitem(dash_app._STATE, "datasets", OrderedDict())
    monkeypatch.setitem(dash_app._STATE, "analyses", OrderedDict())
    X, y = classification_data
    frame = X.assign(T=np.arange(len(y)) % 2, Y=y, oracle=0.1)
    encoded = "data:text/csv;base64," + b64encode(frame.to_csv(index=False).encode()).decode()
    metadata = {
        "treatment": "T",
        "outcome": "Y",
        "adjustment": ["a", "b"],
        "oracle_tau_column": "oracle",
    }
    _, note, _ = callbacks["_study_metadata"]({}, "unknown", ["a", "b"])
    assert note == "Adjustment set: a, b"
    assert callbacks["_theme"]("unknown").endswith("theme-ocean")
    assert callbacks["_source_view"]("upload")[0] == {"display": "none"}
    assert callbacks["_download_metadata_template"](0) is dash.no_update

    load = callbacks["_load"]
    assert load("upload", None, None, None, None, None)[0] is dash.no_update
    assert "Dataset error" in load("upload", None, "bad", None, "data.csv", None)[-1]
    key, *options = load("upload", None, encoded, None, "data.csv", None)
    assert "260 rows" in options[-1]
    monkeypatch.setitem(dash_app._STATE["datasets"][key], "meta", metadata)
    tune = callbacks["_run"]
    args = ("T", "Y", ["a", "b"], [], "quick", "roc_auc")
    assert tune(0, key, *args)[0] is dash.no_update
    assert "reload the dataset" in tune(1, "expired", *args)[1]
    analysis_key, status, _, view = tune(1, key, *args)
    assert view == "results", status
    assert "260 rows" in status
    analysis = dash_app._STATE["analyses"][analysis_key]
    np.testing.assert_allclose(analysis["oracle_tau"], 0.1)
    pages = callbacks["_render_results"](analysis_key, "Ocean")
    assert all(pages)
    assert "Treatment-effect distribution" in str(pages[1])
    assert callbacks["_render_results"]("expired", "Ocean") == ("",) * 5
    assert callbacks["_switch_view"]("results")[0]["display"] == "none"
    assert callbacks["_switch_view"]("setup")[1]["display"] == "none"
    for trigger, expected in (("cd-nav-setup", "setup"), ("cd-nav-results", "results")):
        monkeypatch.setattr(dash, "ctx", SimpleNamespace(triggered_id=trigger))
        assert callbacks["_navigate"](None, None, None, analysis_key) == expected
    assert callbacks["_navigate"](None, None, None, "expired") is dash.no_update


def test_strict_topk_python_scores_dense_and_sparse_consistently(monkeypatch):
    from hugiml import _classifier_features

    y = np.tile([0, 1], 20)
    noise = np.repeat(np.arange(20), 2)
    X = np.column_stack([noise, y, y])
    names = ["orig:x", "pattern:first", "pattern:second"]
    model = HUGIMLClassifier(topK=1, topk_budget_strict=True)
    native_scores, native_mask = model._strict_topk_dense_column_scores(X, y, names, top_k=1)

    monkeypatch.setattr(_classifier_features, "_CORE_AVAILABLE", False)
    scores, mask = model._strict_topk_dense_column_scores(X, y, names, top_k=1)
    sparse_scores = model._strict_topk_column_scores(sparse.csr_matrix(X), y, names)
    np.testing.assert_allclose(scores, native_scores)
    np.testing.assert_allclose(scores, sparse_scores)
    np.testing.assert_array_equal(native_mask, mask)
    np.testing.assert_array_equal(mask, [False, True, False])
    np.testing.assert_array_equal(scores, [0.0, 1.0, 1.0])

    monkeypatch.setattr(model, "_get_downstream_feature_names_full", lambda: names)
    filtered = model._apply_strict_topk_budget_fit(sparse.csr_matrix(X), y)
    np.testing.assert_array_equal(filtered.toarray()[:, 0], y)
    np.testing.assert_array_equal(
        model._apply_strict_topk_budget_transform(sparse.csr_matrix(X)).toarray(),
        filtered.toarray(),
    )
    assert model._get_downstream_feature_names() == ["pattern:first"]
    np.testing.assert_array_equal(
        model._strict_topk_column_scores(sparse.csr_matrix(X), np.zeros_like(y), names),
        np.zeros(3),
    )


@pytest.mark.parametrize("extension", ["tsv", "xlsx", "parquet"])
def test_causal_data_upload_round_trip(extension):
    from base64 import b64encode
    from io import BytesIO

    from hugiml.causal_dashboard.data import read_data_upload

    frame = pd.DataFrame({"T": [1, 0], "Y": [0, 1], "label": ["low", "high"]})
    if extension == "tsv":
        payload = frame.to_csv(index=False, sep="\t").encode()
    else:
        buffer = BytesIO()
        if extension == "xlsx":
            pytest.importorskip("openpyxl")
            frame.to_excel(buffer, index=False, engine="openpyxl")
        else:
            pytest.importorskip("pyarrow")
            frame.to_parquet(buffer, index=False)
        payload = buffer.getvalue()
    content = "data:application/octet-stream;base64," + b64encode(payload).decode()
    pd.testing.assert_frame_equal(read_data_upload(content, f"DATA.{extension}"), frame)


@pytest.mark.parametrize(
    ("payload", "extension", "message"),
    [
        ("", "csv", "payload is empty"),
        ("@@@@", "csv", "not valid base64"),
        ("VAowCjEK", "csv", "at least two columns"),
        ("VCxZCg==", "csv", "dataset is empty"),
        ("VCxZCg==", "txt", "Supported data uploads"),
        ("W10=", "json", "must be a JSON object"),
        ("/w==", "json", "not valid UTF-8 JSON"),
    ],
)
def test_causal_upload_reports_rejected_payloads(payload, extension, message):
    from hugiml.causal_dashboard.data import read_data_upload, read_metadata_upload

    reader = read_metadata_upload if extension == "json" else read_data_upload
    with pytest.raises(ValueError, match=message):
        reader(f"data:application/octet-stream;base64,{payload}", f"file.{extension}")


@pytest.mark.parametrize(
    ("change", "params", "message"),
    [
        ("array", {}, "requires a pandas DataFrame"),
        ("remove treatment", {}, "is not present"),
        ("short outcome", {}, "different row counts"),
        ("invalid treatment", {}, "must be binary"),
        ("single arm", {}, "Both treatment arms"),
        ("single outcome class", {}, "requires both classes"),
        ("remove covariates", {}, "At least one pre-treatment covariate"),
        (None, {"covariates": ["T"]}, "must not appear in covariates"),
        (None, {"calibration": "unknown"}, "calibration must be"),
        (None, {"tuning_fraction": 0.5}, "holdout fractions"),
    ],
)
def test_causal_classifier_validates_data_and_design(change, params, message):
    frame = pd.DataFrame({"T": [0, 0, 1, 1], "x": [1.0, 2.0, 3.0, 4.0]})
    y = np.array([0, 1, 0, 1])
    if change == "array":
        frame = frame.to_numpy()
    elif change == "remove treatment":
        frame = frame[["x"]]
    elif change == "short outcome":
        y = y[:-1]
    elif change == "invalid treatment":
        frame["T"] *= 2
    elif change == "single arm":
        frame["T"] = 0
    elif change == "single outcome class":
        y[:] = 0
    elif change == "remove covariates":
        frame = frame[["T"]]
    with pytest.raises(TypeError if change == "array" else ValueError, match=message):
        CausalHUGClassifier(treatment="T", **params).fit(frame, y)


def test_lookahead_rpte_prefix_keeps_predictions_and_audit_state_aligned():
    rng = np.random.default_rng(11)
    raw = rng.integers(0, 2, size=(700, 4))
    X = pd.DataFrame(raw, columns=["x0", "x1", "x2", "x3"])
    y = raw[:, 0] ^ raw[:, 1] ^ raw[:, 2]
    head = rpte.LeafWiseBoundedLookaheadRPTEFeatureLR(
        n_estimators=3,
        depth=2,
        enable_lookahead=True,
        min_samples_leaf=5,
        random_state=11,
        reserve_raw_features=False,
        use_statistical_acceptance=False,
        lookahead_min_probe_ig=0.0,
        min_weighted_probe_gain=0.0,
        min_tree_residual_gain=0.0,
    )
    model = HUGIMLClassifier(
        B=-1,
        adaptive_binning=True,
        L=2,
        topK=20,
        G=0.001,
        feature_mode="original_plus_patterns",
        augmented_pair_transforms=True,
        convert_binary_to_categorical=False,
        base_estimator=head,
        n_jobs=1,
    ).fit(X, y)
    fitted = model.model_.named_steps["clf"]
    fe = fitted.fe_
    assert fe._default_fe is None
    assert len(fe.trees_) > 1
    growth = fe.growth_summary()
    assert {row["tree"] for row in growth} == set(range(len(fe.trees_)))
    owners = fe.leaf_raw_owner_sets()
    assert owners and set().union(*owners) <= set(X.columns)
    with pytest.raises(NotImplementedError, match="growth_summary"):
        fe.rule_table(fitted.leaf_coefficients())
    downstream = model.transform(X)
    before = fe.transform_leaves(downstream)
    first_width = len(fe.tree_leaf_ids_[0])
    fe.retain_tree_prefix(1)
    np.testing.assert_array_equal(
        fe.transform_leaves(downstream).toarray(), before[:, :first_width].toarray()
    )
    assert fe.leaf_raw_owner_sets() == owners[:first_width]
    assert all(row["tree"] == 0 for row in fe.growth_summary())
    assert len(fe.deviance_history_) == 2
    score = fe.boosted_decision_function(downstream)
    assignments = rpte._native.rpte_apply_tree(fe._dense(downstream), fe.trees_[0])
    expected = [fe.base_log_odds_ + fe.tree_leaf_values_[0][int(leaf)] for leaf in assignments]
    np.testing.assert_allclose(score, expected)


@pytest.mark.parametrize(
    "output_layout", ["binary-list", "class-first", "single-output", "single-feature"]
)
def test_shap_output_layouts(output_layout):
    from hugiml.explainability import _normalize_shap_values, _select_shap_feature_columns

    matrix = np.arange(12).reshape(4, 3)
    n_classes, n_features = 2, 3
    if output_layout == "binary-list":
        values = [-matrix, matrix]
        expected = matrix
    elif output_layout == "class-first":
        n_classes = 3
        values = [matrix, matrix + 1, matrix + 2]
        expected = np.stack(values, axis=-1)
        values = np.stack(values, axis=0)
    elif output_layout == "single-output":
        values = matrix[:, :, None]
        expected = matrix
    else:
        n_features = 1
        values = matrix[:, 0]
        expected = matrix[:, :1]
    normalized = _normalize_shap_values(
        values, n_samples=4, n_features=n_features, n_classes=n_classes
    )
    np.testing.assert_array_equal(normalized, expected)
    np.testing.assert_array_equal(_select_shap_feature_columns(normalized, [0]), expected[:, :1])


@pytest.mark.parametrize("shape", [(2, 2), (5, 2, 7), (6,)])
def test_shap_rejects_misaligned_attributions(shape):
    from hugiml.explainability import _normalize_shap_values

    with pytest.raises(RuntimeError, match="SHAP returned"):
        _normalize_shap_values(np.zeros(shape), n_samples=4, n_features=3, n_classes=2)


@pytest.mark.parametrize("failure", [MemoryError("out of memory"), RuntimeError("unexpected")])
def test_staged_mining_distinguishes_memory_exhaustion_from_other_failures(monkeypatch, failure):
    from unittest.mock import Mock

    from hugiml import _classifier_training
    from hugiml.exceptions import HUGIMLDegradedWarning

    model = HUGIMLClassifier(L=2, mining_degradation_policy="allow")
    model.td_ = object()
    native_mine = Mock(side_effect=failure)
    monkeypatch.setattr(_classifier_training._core, "mine_patterns", native_mine)
    if isinstance(failure, MemoryError):
        with pytest.warns(HUGIMLDegradedWarning, match="All staged mining attempts"):
            assert model._mine_with_fallback(np.array([0, 1]), 2, 12, deadline=None) == []
        assert [call.args[3] for call in native_mine.call_args_list] == [12, 6, 3, 3]
        assert [entry["status"] for entry in model.mining_audit_log_] == ["memory_error"] * 4 + [
            "no_patterns"
        ]
    else:
        with pytest.raises(RuntimeError, match="unexpected"):
            model._mine_with_fallback(np.array([0, 1]), 2, 12, deadline=None)
        assert native_mine.call_count == 1
        assert model.mining_audit_log_[0]["status"] == "exception"


@pytest.mark.parametrize(
    ("grid", "message"),
    [
        ({}, "non-empty dict"),
        ({"G": []}, "at least one value"),
        ({"B": 5, "max_iter": [100, 150]}, "Varying unsupported keys"),
        ({"adaptive_binning": [False]}, "requires adaptive_binning=True"),
        ({"topK": [0]}, "supports positive integer topK"),
        ({"L": [-1]}, "supports L >= 1"),
        ({"feature_mode": "unknown"}, "Unsupported feature_mode"),
    ],
)
def test_fast_grid_rejects_unsupported_candidate_grids(classification_data, grid, message):
    from hugiml.exceptions import HUGIMLParamError

    X, y = classification_data
    with pytest.raises(HUGIMLParamError, match=message):
        HUGIMLClassifier.fast_grid_tune(
            X.iloc[:200], y[:200], X.iloc[200:], y[200:], param_grid=grid
        )


def test_multiclass_ebm_infers_term_arity_without_counting_classes_as_features():
    from hugiml.compute_complexity import get_complexity_report, get_instance_inspection_units

    scores = [np.array([[0.4, 0, -0.4], [0, 0, 0]]), np.zeros((2, 2, 3))]
    scores[1][0, 1] = [0, 1e-12, 1e-3]
    model = SimpleNamespace(
        term_scores_=scores,
        classes_=np.array([0, 1, 2]),
        eval_terms=lambda X: np.array(
            [[scores[0][0], scores[1][0, 1]], [scores[0][1], scores[1][1, 1]]]
        ),
    )
    report = get_complexity_report(model)
    assert report["model_units"]["value"] == 2
    assert report["model_inspection_units"]["value"] == 4
    assert report["model_inspection_units"]["term_arities"] == [1, 2]
    np.testing.assert_array_equal(get_instance_inspection_units(model, np.zeros((2, 2))), [3, 0])


def test_cv_recovers_from_cached_fold_failure(classification_data, monkeypatch):
    from unittest.mock import Mock

    from sklearn.model_selection import StratifiedKFold

    X, y = classification_data
    kwargs = {
        "param_grid": {"L": [1], "topK": [8, 12]},
        "base_params": {"n_jobs": 1, "augmented_pair_transforms": False},
        "scoring": "accuracy",
        "cv": StratifiedKFold(n_splits=2),
    }
    uncached = HUGIMLClassifier.tune(X.to_numpy(), y, use_fast_path=False, **kwargs)
    unavailable = Mock(side_effect=RuntimeError("cached fit unavailable"))
    monkeypatch.setattr(HUGIMLClassifier, "fast_grid_tune", unavailable)
    recovered = HUGIMLClassifier.tune(X.to_numpy(), y, **kwargs)
    assert unavailable.call_count == 2
    assert recovered.best_params == uncached.best_params
    assert recovered.best_score == uncached.best_score
    assert recovered.best_model is recovered.best_estimator_
    assert recovered.cv_results is recovered.results_
    assert len(recovered.cv_splits) == 2
    assert not recovered.fast_path_used_
    np.testing.assert_allclose(
        recovered.best_model.predict_proba(X.to_numpy()),
        uncached.best_model.predict_proba(X.to_numpy()),
    )


def test_causal_tuning_falls_back_for_arm_without_validation_events():
    rng = np.random.default_rng(35)
    n = 160
    treatment = np.repeat([0, 1], n // 2)
    x = rng.normal(size=n)
    y = (x > 0.2).astype(int)
    y[: n // 2] = 0
    y[np.argmax(x[: n // 2])] = 1
    data = pd.DataFrame({"T": treatment, "x": x})
    causal = CausalHUGClassifier(
        treatment="T",
        param_grid={"L": [1], "topK": [10], "base_estimator": [None]},
        min_arm_rows=10,
        min_arm_events=1,
        tuning_fraction=0.2,
        random_state=0,
        hug_base_params={
            "n_jobs": 1,
            "augmented_pair_transforms": False,
            "execution_mode": "audit",
        },
    ).fit(data, y)
    assert causal.tuning_results_[0]["method"] == "fallback_no_valid_auc"
    assert np.isnan(causal.best_scores_[0])
    assert np.isfinite(causal.best_scores_[1])
    assert not causal.vocabulary_frame().empty
    assert causal.control_model_.execution_mode == causal.treatment_model_.execution_mode == "audit"
    assert causal.control_model_.predict_proba(data[["x"]]).shape == (n, 2)


def test_native_memory_failure_in_timeout_recovery_is_audited(monkeypatch):
    from unittest.mock import Mock

    from hugiml import _classifier_training
    from hugiml.exceptions import HUGIMLTimeoutError

    model = HUGIMLClassifier(L=2)
    model.td_ = object()
    native_mine = Mock(side_effect=MemoryError("native recovery unavailable"))
    monkeypatch.setattr(_classifier_training._core, "mine_patterns", native_mine)
    monkeypatch.setattr(_classifier_training, "time", SimpleNamespace(perf_counter=lambda: 12.0))
    with pytest.raises(HUGIMLTimeoutError, match="minimal recovery configuration also failed"):
        model._mine_with_fallback(np.array([0, 1]), 2, 12, deadline=10.0)
    assert [entry["status"] for entry in model.mining_audit_log_] == [
        "deadline_exhausted_before_attempt",
        "failed",
    ]
    assert model.mining_audit_log_[-1]["exception_type"] == "MemoryError"


def test_complexity_unwraps_search_and_applies_pipeline_transformers(classification_data):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    from hugiml.compute_complexity import get_complexity_report, get_instance_inspection_units

    X, y = classification_data
    pipeline = Pipeline(
        [("skip", "passthrough"), ("scale", StandardScaler()), ("clf", LogisticRegression())]
    )
    pipeline.fit(X, y)
    search = SimpleNamespace(best_estimator_=pipeline)
    model = pipeline.named_steps["clf"]
    transformed = pipeline.named_steps["scale"].transform(X.iloc[:1])
    expected = get_instance_inspection_units(model, transformed)
    np.testing.assert_array_equal(get_instance_inspection_units(search, X.iloc[:1]), expected)
    details = get_complexity_report(search, X=X.iloc[:1])["instance_inspection_units"]
    assert details["value"] == details["ci_lower"] == details["ci_upper"] == expected[0]
    assert details["standard_error"] == details["std"] == 0


def test_old_native_wheel_coo_matrix_matches_csr(classification_data, monkeypatch):
    from hugiml import _classifier_prediction, _classifier_training

    X, y = classification_data
    core = _classifier_training._core
    native = core.prepare_and_mine_l1
    monkeypatch.setenv("HUGIML_DISABLE_NUMERIC_L1_FASTPATH", "1")
    params = {
        "B": 5,
        "L": 1,
        "topK": 12,
        "n_jobs": 1,
        "adaptive_binning": False,
        "augmented_pair_transforms": False,
    }
    modern = HUGIMLClassifier(**params).fit(X, y)

    def coo_only(*args, **kwargs):
        result = native(*args, **kwargs)
        return SimpleNamespace(td=result.td, patterns=result.patterns, get_coo=result.get_coo)

    monkeypatch.setattr(core, "prepare_and_mine_l1", coo_only)
    monkeypatch.setattr(
        _classifier_prediction, "_core", SimpleNamespace(build_test_matrix=core.build_test_matrix)
    )
    legacy = HUGIMLClassifier(**params).fit(X, y)
    np.testing.assert_array_equal(
        legacy.transform_patterns(X).toarray(), modern.x_train_hup_.toarray()
    )
    np.testing.assert_allclose(legacy.predict_proba(X), modern.predict_proba(X))


@pytest.mark.parametrize(
    "degraded", [MemoryError("native allocation failed"), RuntimeError("hugiml_timeout")]
)
def test_adaptive_binning_preserves_native_resource_errors(
    classification_data, monkeypatch, degraded
):
    from unittest.mock import Mock

    model = HUGIMLClassifier()
    native = Mock(side_effect=degraded)
    fallback = Mock()
    monkeypatch.setattr(model, "_apply_adaptive_binning_cpp_impl", native)
    monkeypatch.setattr(model, "_apply_adaptive_binning", fallback)
    with pytest.raises(type(degraded), match=str(degraded)):
        model._apply_adaptive_binning_cpp(*classification_data)
    fallback.assert_not_called()


def test_sbom_uses_alternate_distribution_spelling_and_reports_missing_metadata(
    monkeypatch, tmp_path
):
    import json
    from importlib import metadata

    from hugiml import __version__
    from hugiml.serialization import generate_sbom

    real_version = metadata.version

    def version(name):
        if name in ("numpy", "scikit-learn", "hugiml-core"):
            raise metadata.PackageNotFoundError(name)
        if name == "scikit_learn":
            return "1.2.0"
        return real_version(name)

    monkeypatch.setattr(metadata, "version", version)
    path = tmp_path / "sbom.json"
    report = generate_sbom(path)
    assert json.loads(path.read_text(encoding="utf-8")) == report
    versions = {dep["name"]: dep["version"] for dep in report["components"]}
    assert versions["numpy"] == "unknown"
    assert versions["scikit-learn"] == "1.2.0"
    assert report["metadata"]["component"]["version"] == __version__


@pytest.mark.parametrize(
    ("name", "bad_value"),
    [
        ("patterns_", []),
        ("model_", None),
        ("td_", None),
    ],
)
def test_predict_reports_incomplete_fitted_state(classification_data, monkeypatch, name, bad_value):
    from hugiml.exceptions import HUGIMLPredictionError

    X, y = classification_data
    model = HUGIMLClassifier(
        L=1, n_jobs=1, topK=8, augmented_pair_transforms=False, feature_mode="patterns_only"
    ).fit(X, y)
    if name == "model_":
        monkeypatch.delattr(model, name)
    else:
        monkeypatch.setattr(model, name, bad_value)
    with pytest.raises(
        HUGIMLPredictionError, match="no patterns|model missing|Transaction data missing"
    ):
        model.predict_proba(X.iloc[:2])


@pytest.mark.parametrize(
    ("rows", "original_count", "bad_fraction", "median_vif", "expect_sgd"),
    [
        (20000, 2, 0.5, 1000.0, True),
        (19999, 2, 0.5, 1000.0, False),
        (20000, 0, 0.5, 1000.0, False),
        (20000, 2, 0.49, 1000.0, False),
        (20000, 2, 0.5, 999.0, False),
    ],
)
def test_adaptive_l1_switches_only_for_large_collinear_designs(
    rows, original_count, bad_fraction, median_vif, expect_sgd
):
    from sklearn.linear_model import LogisticRegression, SGDClassifier

    model = HUGIMLClassifier(lr_solver="adaptive_l1")
    model._benchmark_lr_C = 2.0
    model.x_train_downstream_ = sparse.csr_matrix((rows, 2))
    model._downstream_lr_canonicalization_ = {
        "original_columns_in_vif_analysis": original_count,
        "original_vif_fraction_above_threshold": bad_fraction,
        "original_median_vif": median_vif,
    }
    binary = model._make_estimator(2)
    if expect_sgd:
        assert isinstance(binary, SGDClassifier)
        assert binary.alpha == pytest.approx(1.0 / (2.0 * rows))
        assert model._adaptive_l1_solver_reason_["n_rows"] == rows
    else:
        assert isinstance(binary, LogisticRegression)
        assert binary.solver == "liblinear"
    assert model._make_estimator(3).solver == "saga"


def test_legacy_binning_schema_predicts_with_explicit_column_types(classification_data):
    X, y = classification_data
    frame = X.loc[:, ["a", "b", "c"]].copy()
    frame["a"] = frame["a"].round().astype(int)
    frame["c"] = np.where(frame["c"] > 0, "high", "low")
    params = {
        "L": 1,
        "B": 5,
        "n_jobs": 1,
        "adaptive_binning": False,
        "augmented_pair_transforms": False,
    }
    inferred = HUGIMLClassifier(**params).fit(frame, y)
    explicit = HUGIMLClassifier(
        **params, allCols=[["a"], ["b"], ["c"]], origColumns=["a", "b", "c"]
    ).fit(frame, y)
    assert explicit.get_hug_features() == inferred.get_hug_features()
    np.testing.assert_allclose(explicit.predict_proba(frame), inferred.predict_proba(frame))


def test_mining_exhaustion_returns_prior_from_public_fit(classification_data, monkeypatch):
    from unittest.mock import Mock

    from hugiml import _classifier_training
    from hugiml.exceptions import HUGIMLDegradedWarning

    X, y = classification_data
    model = HUGIMLClassifier(
        B=4,
        L=2,
        topK=12,
        n_jobs=1,
        use_hotpath=False,
        augmented_pair_transforms=False,
        adaptive_binning=False,
        feature_mode="patterns_only",
    )
    native_mine = Mock(side_effect=MemoryError("native allocation refused"))
    monkeypatch.setattr(_classifier_training._core, "mine_patterns", native_mine)
    with pytest.warns(HUGIMLDegradedWarning):
        model.fit(X, y)
    assert native_mine.call_count == 4
    assert model.fallback_strategy_ == "constant_prior"
    np.testing.assert_allclose(model.predict_proba(X.iloc[:1])[0], np.bincount(y) / len(y))
    assert model.transform(X.iloc[:1]).shape == (1, 0)


def test_original_topk_sparse_prefilter_reuses_its_training_mask():
    model = HUGIMLClassifier(topK=1, topk_budget_strict=True, feature_mode="original_plus_patterns")
    y = np.tile([0, 1], 20)
    names = ["orig:noise", "orig:signal"]
    X = sparse.csr_matrix(np.column_stack([np.repeat(np.arange(20), 2), y]))
    train, selected = model._select_original_topk_fit(X, y, names)
    assert selected == ["orig:signal"]
    updated = sparse.csr_matrix(np.column_stack([y, 1 - y]))
    transform, transformed_names = model._select_original_topk_transform(updated, names)
    assert transformed_names == selected
    np.testing.assert_array_equal(train.toarray()[:, 0], y)
    np.testing.assert_array_equal(transform.toarray()[:, 0], 1 - y)


@pytest.mark.parametrize(
    ("labels", "accept"),
    [
        (np.array([0, 1.0, np.int64(0)], dtype=object), True),
        (np.array([0, float("nan")], dtype=object), False),
        (np.array([0, float("inf")], dtype=object), False),
        (np.array([0, 2**63], dtype=object), False),
        (np.array([0, 0.5], dtype=object), False),
        (np.array([0, "1"], dtype=object), False),
        (np.array(["0", "1"]), False),
    ],
)
def test_prepare_xy_requires_exact_integer_labels(labels, accept):
    frame = pd.DataFrame({"x": np.arange(len(labels))})
    model = HUGIMLClassifier()
    if accept:
        _, prepared = model.prepareXy(frame, labels)
        np.testing.assert_array_equal(prepared, [0, 1, 0])
        assert prepared.dtype == np.int64
    else:
        with pytest.raises(HUGIMLValidationError, match="finite integer class labels"):
            model.prepareXy(frame, labels)


def test_zero_variance_detection_handles_missing_and_unhashable_objects():
    values = np.empty((3, 3), dtype=object)
    values[:, 0] = [None, ["same"], ["same"]]
    values[:, 1] = [["first"], ["first"], ["other"]]
    values[:, 2] = [None, pd.NA, np.nan]
    model = HUGIMLClassifier()
    model.feature_names_in_ = ["constant", "variable", "missing"]
    assert model._identify_zero_variance_columns(values) == ["constant", "missing"]


def test_adaptive_binning_handles_non_runtime_native_failure(classification_data, monkeypatch):
    from unittest.mock import Mock

    X, y = classification_data
    model = HUGIMLClassifier(
        adaptive_binning_sample_frac=0.5, adaptive_binning_sample_random_state=3
    )
    model._resolve_col_meta(X)
    native = Mock(side_effect=ValueError("native selector rejected data"))
    monkeypatch.setattr(model, "_apply_adaptive_binning_cpp_impl", native)
    fallback = model._apply_adaptive_binning_cpp(X, y)
    expected = model._apply_adaptive_binning(X, y)
    pd.testing.assert_frame_equal(fallback, expected)
    native.assert_called_once_with(X, y)


def test_legacy_constant_prior_model_recovers_missing_summary_fields(
    classification_data, monkeypatch
):
    from unittest.mock import Mock

    from hugiml import _classifier_training

    X, y = classification_data
    model = HUGIMLClassifier(
        B=4,
        L=2,
        topK=8,
        n_jobs=1,
        use_hotpath=False,
        augmented_pair_transforms=False,
        adaptive_binning=False,
        feature_mode="patterns_only",
    )
    monkeypatch.setattr(_classifier_training._core, "mine_patterns", Mock(return_value=[]))
    model.fit(X, y)
    monkeypatch.delattr(model, "fallback_class_prior_")
    monkeypatch.delattr(model, "fallback_majority_class_")
    values = X.iloc[:3].to_numpy()
    np.testing.assert_allclose(model.predict_proba(values), np.full((3, 2), 0.5))
    np.testing.assert_array_equal(model.predict(values), np.repeat(model.classes_[0], 3))


@pytest.mark.parametrize("shell_open", ["works", "fails", "both_fail"])
def test_causal_launcher_browser_fallback_on_windows(monkeypatch, shell_open):
    from contextlib import nullcontext
    from unittest.mock import Mock

    from hugiml.causal_dashboard import launcher

    url = "http://localhost:8123/"
    startfile = Mock(side_effect=None if shell_open == "works" else OSError("shell unavailable"))
    browser = Mock(side_effect=RuntimeError("browser unavailable") if shell_open == "both_fail" else None)
    monkeypatch.setattr(launcher, "os", SimpleNamespace(startfile=startfile))
    monkeypatch.setattr(launcher, "sys", SimpleNamespace(platform="win32"))
    monkeypatch.setattr(launcher.socket, "create_connection", lambda *args, **kwargs: nullcontext())
    monkeypatch.setattr(launcher.webbrowser, "open_new_tab", browser)

    launcher._open_when_ready("127.0.0.1", 8123, url)

    startfile.assert_called_once_with(url)
    if shell_open == "works":
        browser.assert_not_called()
    else:
        browser.assert_called_once_with(url)


def test_causal_launcher_propagates_unrelated_import_failure(monkeypatch):
    import builtins

    from hugiml.causal_dashboard import launcher

    real_import = builtins.__import__
    failure = ModuleNotFoundError("missing module", name="plotly")

    def import_causal_dashboard(name, *args, **kwargs):
        if name == "dash_app":
            raise failure
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", import_causal_dashboard)
    with pytest.raises(ModuleNotFoundError) as caught:
        launcher.main(["--no-open"])
    assert caught.value is failure


@pytest.mark.parametrize("scoring", ["roc_auc", "log_loss", "balanced_accuracy"])
def test_tuning_scores_through_public_api_when_validation_cache_fails(
    classification_data, monkeypatch, scoring
):
    from hugiml._classifier_tuning import _hugiml_score_model_for_tune

    X, y = classification_data
    train, valid = X.iloc[:180], X.iloc[180:]
    model = HUGIMLClassifier(L=1, n_jobs=1, adaptive_binning=True).fit(train, y[:180])
    expected = _hugiml_score_model_for_tune(model, valid, y[180:], scoring)

    class BrokenCache(dict):
        def get(self, key, default=None):
            raise ValueError("Validation cache unavailable")

    actual = _hugiml_score_model_for_tune(model, valid, y[180:], scoring, BrokenCache())

    assert actual == pytest.approx(expected)

@pytest.mark.parametrize(
    "strategy,sampler_name",
    [
        ("smote", "SMOTE"),
        ("random_oversample", "RandomOverSampler"),
        ("random_undersample", "RandomUnderSampler"),
    ],
)
def test_imbalanced_pipeline_passes_downstream_matrix_to_sampler(
    classification_data, monkeypatch, strategy, sampler_name
):
    import sys
    from types import ModuleType

    from hugiml.multiclass import make_imbalanced_pipeline

    X, y = classification_data
    selected = np.r_[np.flatnonzero(y == 0)[:35], np.flatnonzero(y == 1)[:10]]
    train, target = X.iloc[selected], y[selected]
    feature_mode = "original_plus_patterns" if strategy == "smote" else "patterns_only"
    params = {"B": 5, "L": 1, "topK": 12, "n_jobs": 1, "feature_mode": feature_mode}
    fitted = HUGIMLClassifier(**params).fit(train, target)
    observed = []

    def sampler(*, sampling_strategy, random_state):
        assert sampling_strategy == "auto"
        assert random_state == 17

        def resample(features, labels):
            observed.append(features.copy())
            np.testing.assert_array_equal(labels, target)
            indices = np.r_[np.flatnonzero(labels == 0)[:10], np.flatnonzero(labels == 1)]
            return features[indices], labels[indices]

        return SimpleNamespace(fit_resample=resample)

    sampling_module = "under_sampling" if strategy == "random_undersample" else "over_sampling"
    module = ModuleType(f"imblearn.{sampling_module}")
    setattr(module, sampler_name, sampler)
    monkeypatch.setitem(sys.modules, "imblearn", ModuleType("imblearn"))
    monkeypatch.setitem(sys.modules, module.__name__, module)

    pipeline = make_imbalanced_pipeline(
        HUGIMLClassifier(**params), strategy=strategy, random_state=17
    ).fit(train, target)

    assert len(observed) == 1
    expected = fitted.x_train_downstream_
    if sparse.issparse(expected):
        expected = expected.toarray()
    np.testing.assert_allclose(observed[0], expected)
    assert pipeline.get_hug_features() == fitted.get_hug_features()
    probabilities = pipeline.predict_proba(train)
    np.testing.assert_allclose(probabilities.sum(axis=1), 1.0)
    np.testing.assert_array_equal(pipeline.predict(train), pipeline.classes_[probabilities.argmax(axis=1)])


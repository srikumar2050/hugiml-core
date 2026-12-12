from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from sklearn.tree import DecisionTreeClassifier

from hugiml import HUGIMLClassifier
from hugiml import rpte_bounded_lookahead_leafwise as rpte
from hugiml.compute_complexity import get_complexity, get_complexity_report
from hugiml.exceptions import HUGIMLParamError, HUGIMLValidationError


def test_rpte_tree_path_rules_reproduce_leaf_membership():
    X = np.repeat([[0, 0], [0, 1], [1, 0], [1, 1]], 12, axis=0)
    y = X[:, 0] ^ X[:, 1]
    tree = DecisionTreeClassifier(max_depth=2, random_state=2).fit(X, y)
    names = ["a", "b"]
    for leaf in np.unique(tree.apply(X)):
        binary = rpte.leaf_path_conditions(tree, leaf, names)
        thresholds = rpte.leaf_path_conditions_with_thresholds(tree, leaf, names)
        assert binary == [(name, str(int(right))) for name, _, right in thresholds]
        mask = np.ones(len(X), dtype=bool)
        for name, threshold, right in thresholds:
            decision = X[:, names.index(name)] > threshold
            mask &= decision if right else ~decision
        np.testing.assert_array_equal(mask, tree.apply(X) == leaf)


def test_default_rpte_rule_table_preserves_leaf_weights():
    X = np.repeat([[0, 0], [0, 1], [1, 0], [1, 1]], 12, axis=0)
    y = X[:, 0] ^ X[:, 1]
    estimator = rpte._DefaultRPTEFeatureLR(n_estimators=2, min_samples_leaf=2)
    with pytest.raises(ValueError, match="binary"):
        estimator.fit(X, np.zeros(len(X)))
    estimator.fit(X, y)
    probability = estimator.predict_proba(X)
    np.testing.assert_array_equal(estimator.predict(X), (probability[:, 1] >= 0.5).astype(int))
    assert np.allclose(probability.sum(axis=1), 1)
    names = ["a", "b"]
    rows = estimator.rule_table(names)
    assert rows
    weights = [abs(row["coefficient"]) for row in rows]
    assert weights == sorted(weights, reverse=True)
    scorer = np.zeros(len(X))
    for row in rows:
        cols = estimator.fe_.tree_columns_[row["tree"]]
        tree = estimator.fe_.trees_[row["tree"]]
        scorer += (tree.apply(X[:, cols]) == row["leaf"]) * row["coefficient"]
        assert all(name in names for name, _ in row["conditions"])
    np.testing.assert_allclose(
        scorer + estimator.logistic_.intercept_[0],
        np.log(probability[:, 1] / probability[:, 0]),
        atol=1e-6,
    )


@pytest.mark.parametrize(
    ("labels", "width", "orders"),
    [
        (
            ["", "col2=[1,2), col9=x", "age=[1, 2)", "a=x AND b=z", "7=a & 3=b", "legacy"],
            6,
            [1, 2, 1, 2, 2, 1],
        ),
        (["col2=x, col2=y"], 1, [1]),
        (["a=x AND b=y"], 2, [1, 1]),
    ],
)
def test_legacy_pattern_labels_restore_interaction_mask(monkeypatch, labels, width, orders):
    model = HUGIMLClassifier()
    model._training_pattern_matrix_shape_ = (12, width)
    monkeypatch.setattr(model, "get_hug_features", lambda: labels)
    model._setup_feature_mode_metadata()
    np.testing.assert_array_equal(model._pattern_orders_, orders)
    np.testing.assert_array_equal(model._interaction_pattern_mask_, np.asarray(orders) > 1)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"cv_splits": [([[0, 1]], [2])]}, "1D train and validation"),
        ({"cv_splits": [([], [2])]}, "empty train or validation"),
        ({"cv_splits": [([0, 1], [100])]}, "indices outside"),
        ({"cv_splits": [([0, 1], [1, 2])]}, "overlapping"),
        ({"cv_splits": []}, "produced no splits"),
        ({"cv": 1}, "cv must be >= 2"),
        ({"cv": 2, "cv_n_jobs": 0}, "cv_n_jobs"),
        ({"cv": 2, "refit_n_jobs": 0}, "refit_n_jobs"),
    ],
)
def test_cv_rejects_invalid_fold_and_worker_settings(kwargs, message):
    signal = np.linspace(-5, 5, 60)
    X = pd.DataFrame({"signal": signal, "trig": np.sin(signal)})
    y = (signal > 0).astype(int)
    with pytest.raises(HUGIMLParamError, match=message):
        HUGIMLClassifier.tune(
            X,
            y,
            param_grid={"L": [1], "topK": [8]},
            base_params={"n_jobs": 1, "augmented_pair_transforms": False},
            **kwargs,
        )


def test_cv_auc_reports_a_class_with_insufficient_examples():
    X = pd.DataFrame({"x": np.arange(16)})
    y = np.repeat([0, 1, 2], [7, 8, 1])
    with pytest.raises(HUGIMLValidationError, match=r"Class counts: .*2: 1"):
        HUGIMLClassifier.tune(X, y, param_grid={"L": [1]}, cv=2)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"mode": "unknown"}, "mode must be"),
        ({"coefficient_tolerance": -1}, "finite non-negative"),
        ({"coefficient_tolerance": np.nan}, "finite non-negative"),
        ({"confidence_level": 1}, "between 0 and 1"),
        ({"mode": "instance inspection units"}, "X is required"),
    ],
)
def test_complexity_rejects_invalid_reporting_requests(kwargs, message):
    with pytest.raises(ValueError, match=message):
        get_complexity(SimpleNamespace(coef_=np.array([[1.0]])), **kwargs)


def test_complexity_keeps_global_ebm_report_when_instance_data_is_unavailable():
    model = SimpleNamespace(term_scores_=[np.array([0.0, 0.3])], term_features_=[(0,)])
    assert get_complexity(None) is None
    assert get_complexity_report(None) is None
    assert get_complexity(model, mode="instance inspection units", X=[[0.1]]) is None
    report = get_complexity_report(model, X=[[0.1], [0.3]])
    assert report["model_units"]["value"] == 1
    assert report["instance_inspection_units"]["available"] is False
    assert report["instance_inspection_units"]["n_samples"] == 2


@pytest.mark.parametrize(
    ("base_params", "scoring", "message"),
    [
        ({"max_fit_seconds": 1}, "accuracy", "exact equivalence"),
        ({"max_mining_seconds": 1}, "accuracy", "exact equivalence"),
        ({"execution_mode": "unknown"}, "accuracy", "execution_mode must be"),
        ({}, "unknown", "Unsupported scoring value"),
    ],
)
def test_fast_tuning_rejects_invalid_scoring_or_inexact_cache(base_params, scoring, message):
    signal = np.linspace(-4, 4, 65)
    X = pd.DataFrame({"x": signal})
    y = (signal > 0).astype(int)
    fit, validation = np.arange(65) % 3 != 0, np.arange(65) % 3 == 0
    params = {"n_jobs": 1, "augmented_pair_transforms": False, **base_params}
    with pytest.raises((HUGIMLParamError, HUGIMLValidationError), match=message):
        HUGIMLClassifier.fast_grid_tune(
            X.loc[fit],
            y[fit],
            X.loc[validation],
            y[validation],
            param_grid={"L": [1], "topK": [8]},
            base_params=params,
            scoring=scoring,
        )


@pytest.mark.parametrize(
    "scoring", ["log_loss", "accuracy", "balanced_accuracy", "f1", "f1_macro", "f1_weighted"]
)
def test_fast_tuning_scores_the_fitted_candidate(scoring):
    from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, log_loss

    rng = np.random.default_rng(14)
    X = pd.DataFrame(rng.normal(size=(110, 3)), columns=["a", "b", "c"])
    y = (X.a + 0.2 * X.b > 0).astype(int).to_numpy()
    result = HUGIMLClassifier.fast_grid_tune(
        X.iloc[:75],
        y[:75],
        X.iloc[75:],
        y[75:],
        param_grid={"L": [1], "topK": [9]},
        base_params={"n_jobs": 1, "augmented_pair_transforms": False},
        refit_full=False,
        scoring=scoring,
    )
    model = result["best_model"]
    y_val = y[75:]
    pred = model.predict(X.iloc[75:])
    if scoring == "log_loss":
        score = -log_loss(y_val, model.predict_proba(X.iloc[75:]))
    elif scoring == "accuracy":
        score = accuracy_score(y_val, pred)
    elif scoring == "balanced_accuracy":
        score = balanced_accuracy_score(y_val, pred)
    else:
        average = scoring.removeprefix("f1_") if scoring != "f1" else "binary"
        score = f1_score(y_val, pred, average=average)
    assert result["best_score"] == pytest.approx(score)


@pytest.mark.parametrize(
    ("error", "wrapped_type", "message"),
    [
        (MemoryError("allocation failed"), "HUGIMLMemoryError", "allocation failed"),
        (RuntimeError("hugiml_timeout"), "HUGIMLTimeoutError", "hugiml_timeout"),
        (RuntimeError("other native failure"), "RuntimeError", "other native failure"),
    ],
)
def test_fit_classifies_native_errors(monkeypatch, error, wrapped_type, message):
    from unittest.mock import Mock

    model = HUGIMLClassifier()
    monkeypatch.setattr(model, "_fit_impl", Mock(side_effect=error))
    with pytest.raises(Exception, match=message) as seen:
        model.fit(pd.DataFrame({"x": [0, 1]}), np.array([0, 1]))
    assert type(seen.value).__name__ == wrapped_type
    if type(error) is not type(seen.value):
        assert seen.value.__cause__ is error


def test_fit_explains_missing_native_extension(monkeypatch):
    from hugiml import _classifier_training

    monkeypatch.setattr(_classifier_training, "_CORE_AVAILABLE", False)
    monkeypatch.setattr(_classifier_training, "_CORE_IMPORT_ERROR", "native module unavailable")
    with pytest.raises(ImportError, match="native module unavailable") as seen:
        HUGIMLClassifier().fit(pd.DataFrame({"x": [0, 1]}), np.array([0, 1]))
    assert "build_ext --inplace" in str(seen.value)


@pytest.mark.parametrize("invalid_limit", ["no-limit", "0", "-1"])
def test_model_load_rejects_invalid_byte_limit(tmp_path, monkeypatch, invalid_limit):
    import zipfile

    from hugiml.exceptions import HUGIMLSerializationError
    from hugiml.serialization import load_model

    path = tmp_path / "model.hugiml"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("manifest.json", "{}")
    monkeypatch.setenv("HUGIML_MODEL_MAX_BYTES", invalid_limit)
    with pytest.raises(HUGIMLSerializationError, match="must be a positive integer"):
        load_model(path)


@pytest.mark.parametrize("format_mode", ["patterns_only", "original_plus_patterns"])
@pytest.mark.parametrize("width_limit", [0, 99])
def test_downstream_blocks_preserve_numeric_values_and_layout(format_mode, width_limit):
    from scipy import sparse

    model = HUGIMLClassifier(feature_mode=format_mode, dense_downstream_max_width=width_limit)
    block = sparse.coo_matrix([[1], [0]], dtype=np.float64)
    original = np.array([[2.0], [3.0]])
    result = model._combine_downstream_blocks([None, original, block], 2)
    assert sparse.issparse(result) == (format_mode == "patterns_only" or width_limit == 0)
    assert result.dtype == np.float32
    np.testing.assert_array_equal(
        result.toarray() if sparse.issparse(result) else result, [[2.0, 1.0], [3.0, 0.0]]
    )
    empty = model._combine_downstream_blocks([None, np.empty((2, 0))], 2)
    assert empty.shape == (2, 0)
    assert sparse.issparse(empty) == (format_mode == "patterns_only")


@pytest.mark.parametrize("allocation", ["interaction_only", "equal_split"])
def test_rpte_rule_aggregation_preserves_interaction_weight(allocation):
    from hugiml.rpte_bounded_lookahead_leafwise import aggregate_rule_table_by_raw_source

    raw = {"downstream_feature": "orig:x", "raw_sources": ["x"], "family": "original"}
    pair = {"downstream_feature": "augmented_pair:x+y", "raw_sources": ["y", "x", "y"]}
    rows = [
        {"final_logistic_coefficient": None, "conditions": [raw]},
        {
            "final_logistic_coefficient": 3.0,
            "conditions": [raw, pair, {"downstream_feature": "unmapped"}],
        },
        {"final_logistic_coefficient": -1.0, "conditions": [pair]},
    ]
    report = aggregate_rule_table_by_raw_source(rows, allocation=allocation)
    contributions = {
        row["raw_source"]: row["total_contribution"] for row in report["raw_source_contributions"]
    }
    assert contributions == (
        {"x": 3.0, ("x", "y"): 2.0} if allocation == "interaction_only" else {"x": 4.0, "y": 1.0}
    )
    with pytest.raises(ValueError, match="allocation must be"):
        aggregate_rule_table_by_raw_source(rows, allocation="unknown")


def test_complexity_counts_legacy_rules_and_multiclass_rows():
    from hugiml.compute_complexity import get_instance_inspection_units

    class LegacyRuleFit:
        rules_ = [
            SimpleNamespace(args=[0.4], rule="feature_0 < 3 and feature_1 >= 1"),
            SimpleNamespace(coef=-0.2, rule="feature_0 != 2 and feature_1 == 2"),
            SimpleNamespace(coef=0.0, rule="feature_0 > -100"),
        ]

    X = np.array([[1.0, 2.0], [2.0, 2.0], [3.0, 0.0]])
    single = LegacyRuleFit()
    other = SimpleNamespace(
        get_rules=lambda: [{"term_type": "linear", "coefficient": 0.6, "term": "feature_0"}]
    )
    ensemble = SimpleNamespace(estimators_=[single, other])
    assert get_complexity(ensemble, mode="model units") == 3
    assert get_complexity(ensemble) == 5
    np.testing.assert_array_equal(get_instance_inspection_units(single, X), [4, 2, 0])
    np.testing.assert_array_equal(get_instance_inspection_units(ensemble, X), [5, 3, 1])


def test_complexity_drops_unobservable_rule_membership():
    from hugiml.compute_complexity import get_instance_inspection_units

    X = np.ones((2, 2))
    unsupported = SimpleNamespace(
        get_rules=lambda: [{"rule": "missing <= 2", "coef": 0.3}],
        transform=lambda X: np.ones((len(X), 2)),
    )
    assert get_complexity(unsupported) == 1
    assert get_instance_inspection_units(unsupported, X) is None
    assert get_instance_inspection_units(SimpleNamespace(estimators_=[unsupported]), X) is None


def test_causal_vocabulary_enforces_schema_and_copies_context():
    import json

    from hugiml.causal import SharedSupervisedVocabulary

    X = pd.DataFrame({"x": [-2.0, -1.0, 1.0, 2.0] * 8, "cat": ["a", "b", "a", "b"] * 8})
    y = (X.x > 0).astype(int)
    vocab = SharedSupervisedVocabulary.fit(
        X, y, builder_params={"n_jobs": 1, "b_candidates": np.array([2, 3]).tolist()}
    )
    with pytest.raises(TypeError, match="pandas DataFrame"):
        vocab.prebin(X.to_numpy())
    with pytest.raises(ValueError, match="Missing vocabulary columns"):
        vocab.prebin(X[["x"]])
    with pytest.raises(ValueError, match="Unexpected columns"):
        vocab.prebin(X.assign(drift=0))
    with pytest.raises(ValueError, match="different row counts"):
        SharedSupervisedVocabulary.fit(X, y.iloc[:-1])
    first = vocab.context(X[["cat", "x"]])
    second = vocab.context(X)
    assert first["X_pre"].columns.tolist() == ["x", "cat"]
    first["attrs"]["_bin_edges_"]["x"][0] = 99
    assert second["attrs"]["_bin_edges_"]["x"][0] != 99
    assert json.loads(json.dumps(vocab.to_jsonable()))["feature_names"] == ["x", "cat"]


@pytest.mark.parametrize(
    ("case", "message"),
    [
        ("shape", "equal length"),
        ("one arm", "both 0 and 1"),
        ("propensity", "finite"),
        ("clip", "propensity_clip"),
        ("prediction", "match propensity"),
        ("trim", "trim thresholds"),
    ],
)
def test_cross_fitted_effects_reject_misaligned_inputs(case, message):
    from hugiml.causal import summarize_cross_fitted_effects

    y = np.array([0, 0, 1, 1])
    t = np.array([0, 1, 0, 1])
    p = np.full((1, 4), 0.25)
    pm = p.copy()
    opts = {}
    if case == "shape":
        y = y[:-1]
    elif case == "one arm":
        t[:] = 0
    elif case == "propensity":
        p[0, 0] = np.nan
    elif case == "clip":
        opts["propensity_clip"] = 0
    elif case == "prediction":
        pm = pm[:, :-1]
    else:
        opts["trim_thresholds"] = [0.5]
    with pytest.raises(ValueError, match=message):
        summarize_cross_fitted_effects(y, t, {"model": (p, pm)}, p, **opts)


def test_single_cross_fit_does_not_report_repeat_intervals():
    from hugiml.causal import summarize_cross_fitted_effects

    controls = np.full((1, 4), 0.2)
    summary = summarize_cross_fitted_effects(
        [0, 0, 1, 1],
        [0, 1, 0, 1],
        {"model": (controls, controls + 0.2)},
        np.full((1, 4), 0.15),
        trim_thresholds=[0.0, 0.3],
    )
    row = summary.estimates.iloc[0]
    assert row["Repeated OOF ATE"] == pytest.approx(0.2)
    assert np.isnan(row["ATE 95% CI low"])
    assert summary.overlap_sensitivity["Retained"].tolist() == [1.0, 0.0]


def test_original_feature_subset_preserves_interleaved_numbers_and_categories():
    from scipy import sparse

    frame = pd.DataFrame(
        {
            "value": [10.0, 20.0, 30.0, 40.0],
            "group": ["a", "b", None, "a"],
        }
    )
    model = HUGIMLClassifier(feature_mode="original_plus_patterns")
    model._resolve_col_meta(frame)
    model._prepare_original_features_for_downstream(frame, fit=True)
    model.__dict__.pop("_original_numeric_medians_array_", None)
    columns = ["orig:group_a", "orig:value", "orig:group_<NA>"]

    def matrix(value):
        return value.toarray() if sparse.issparse(value) else value

    test = pd.DataFrame({"value": [np.nan, 30.0, 10.0], "group": ["b", None, "a"]})
    selected, names = model._prepare_selected_original_features_for_downstream_transform(
        test, columns
    )
    selected_array, array_names = (
        model._prepare_selected_original_features_for_downstream_transform(test.to_numpy(), columns)
    )
    assert names == array_names == columns
    np.testing.assert_allclose(matrix(selected_array), matrix(selected))
    np.testing.assert_array_equal(matrix(selected)[:, [0, 2]], [[0, 0], [0, 1], [1, 0]])
    assert matrix(selected)[0, 1] == pytest.approx(0)
    single, single_names = model._prepare_selected_original_features_for_downstream_transform(
        np.array([30.0, "a"], dtype=object), columns
    )
    assert single_names == columns
    assert matrix(single).shape == (1, 3)
    empty, empty_names = model._prepare_selected_original_features_for_downstream_transform(
        test.to_numpy(), []
    )
    assert empty.shape == (3, 0)
    assert empty_names == []


@pytest.mark.parametrize("arity", [2, 3, 4])
def test_feature_metadata_supports_downstream_estimator_setter_versions(arity):
    from hugiml._classifier_support import _wire_hugiml_feature_metadata

    names, catalog, provenance = (
        ["orig:x"],
        [{"name": "pair"}],
        {"pattern:y": {"raw_features": ["y"]}},
    )
    standardization = {"orig:x": {"scale": 3}}
    recorded = []

    def setter(*args):
        if len(args) != arity:
            raise TypeError("unsupported metadata signature")
        recorded.append(args)

    inner = SimpleNamespace(
        set_hugiml_feature_metadata=setter,
        hugiml_feature_names=None,
        hugiml_augmented_catalog=None,
        hugiml_pattern_provenance=None,
        hugiml_original_feature_standardization=None,
        hugiml_feature_source_sets=None,
        lr_source_policy=None,
    )
    wrapped = SimpleNamespace(estimator=inner)
    _wire_hugiml_feature_metadata(
        wrapped, names, catalog, provenance, standardization, [{"x"}], "strict"
    )
    assert recorded == [(names, catalog, provenance, standardization)[:arity]]
    assert inner.hugiml_feature_names == names
    assert inner.hugiml_augmented_catalog == catalog
    assert inner.hugiml_augmented_catalog[0] is not catalog[0]
    assert inner.hugiml_pattern_provenance == provenance
    assert inner.hugiml_original_feature_standardization == standardization
    assert inner.hugiml_feature_source_sets == [frozenset({"x"})]
    assert inner.lr_source_policy == "strict"


def test_rpte_boosting_rejects_updates_that_raise_deviance():
    y = np.array([0.0, 1.0] * 8)
    F = np.zeros(len(y))
    deviance = rpte._native.rpte_binomial_deviance(y, np.full(len(y), 0.5), 1e-12)
    eta, score, loss, accepted = rpte._backtracking_boost_step(y, F, 1 - 2 * y, 1.0, deviance)
    assert not accepted
    assert eta == 1 / 64
    assert loss == deviance
    np.testing.assert_array_equal(score, F)


def test_rpte_constant_features_keep_rows_and_owner_metadata():
    X = np.tile([1.0, -3.0], (20, 1))
    y = np.tile([0, 1], 10)
    model = rpte.LeafWiseBoundedLookaheadRPTEFeatureLR(
        n_estimators=2,
        min_samples_leaf=3,
        enable_lookahead=False,
    ).fit(X, y)
    fe = model.fe_
    assert fe.is_degenerate_
    assert fe._raw_feature_fallback_
    assert fe.growth_summary() == []
    np.testing.assert_array_equal(fe.transform_leaves(X).toarray(), X)
    np.testing.assert_allclose(model.predict_proba(X), np.full((20, 2), 0.5))


def test_lightgbm_adapter_uses_booster_leaf_prediction_if_needed():
    from hugiml.compute_complexity import get_instance_inspection_units

    tree = {
        "left_child": {"leaf_index": 0, "leaf_value": 0.6},
        "right_child": {"leaf_index": 1, "leaf_value": 1e-13},
    }
    booster = SimpleNamespace(
        dump_model=lambda: {"tree_info": [{"tree_structure": tree}]},
        predict=lambda X, pred_leaf: np.array([0, 1]),
    )
    model = SimpleNamespace(booster_=booster)
    X = np.array([[0], [1]])
    assert get_complexity(model, mode="model units") == 1
    np.testing.assert_array_equal(get_instance_inspection_units(model, X), [1, 0])
    booster.predict = lambda X, pred_leaf: np.zeros((len(X), 2), dtype=int)
    assert get_instance_inspection_units(model, X) is None
    del booster.predict
    assert get_instance_inspection_units(model, X) is None


def test_importance_reports_recover_missing_legacy_column_statistics():
    from scipy import sparse

    X = pd.DataFrame({"x": np.linspace(-4, 4, 70), "z": np.cos(np.arange(70))})
    y = (X.x > 0).astype(int)
    model = HUGIMLClassifier(L=1, topK=9, n_jobs=1, augmented_pair_transforms=False).fit(X, y)
    expected = model.feature_importances()
    model.__dict__.pop("_downstream_non_missing_rate_", None)
    model.__dict__.pop("_downstream_variance_", None)
    assert sparse.issparse(model.x_train_downstream_)
    pd.testing.assert_frame_equal(model.feature_importances(), expected, check_exact=False)
    del model.x_train_downstream_
    recovered = model.feature_importances()
    assert recovered["coefficient"].tolist() == expected["coefficient"].tolist()


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ("few rows", "At least 100 complete"),
        ("invalid numeric", "must be binary"),
        ("single arm", "both 0 and 1 groups"),
        ("single class", "both 0 and 1 classes"),
        ("small arm", "at least 50 rows"),
        ("few arm events", "four events and four non-events"),
    ],
)
def test_causal_analysis_requires_estimable_outcomes_in_both_arms(change, message):
    from hugiml.causal_evaluation import fit_analysis

    frame = pd.DataFrame(
        {"x": np.arange(120), "T": np.repeat([0, 1], 60), "Y": np.tile([0, 1], 60)}
    )
    if change == "few rows":
        frame = frame.iloc[:90]
    elif change == "invalid numeric":
        frame["Y"] = "invalid"
    elif change == "single arm":
        frame["T"] = 0
    elif change == "single class":
        frame["Y"] = 0
    elif change == "small arm":
        frame.loc[:30, "T"] = 1
    else:
        frame.loc[frame["T"] == 0, "Y"] = 0
    with pytest.raises(ValueError, match=message):
        fit_analysis(frame, treatment="T", outcome="Y", covariates=["x"], baselines=[])


def test_causal_analysis_keeps_holdout_results_when_optional_robustness_fails(monkeypatch):
    from unittest.mock import Mock

    from hugiml import causal_evaluation

    frame = pd.DataFrame(
        {"x": np.arange(120), "T": np.repeat([0, 1], 60), "Y": np.tile([0, 1], 60)}
    )
    fit = Mock(return_value={})
    robust = Mock(side_effect=RuntimeError("robustness backend could not fit"))
    monkeypatch.setattr(causal_evaluation, "_fit_models_on_training", fit)
    monkeypatch.setattr(causal_evaluation, "_cross_fitted_robustness", robust)
    args = {"treatment": "T", "outcome": "Y", "covariates": ["x"], "baselines": []}
    with pytest.raises(ValueError, match="two distinct non-negative"):
        causal_evaluation.fit_analysis(frame, **args, robust_seeds=[42, 42])
    with pytest.raises(ValueError, match="robust_folds"):
        causal_evaluation.fit_analysis(frame, **args, robust_seeds=[42, 43], robust_folds=1)
    result = causal_evaluation.fit_analysis(frame, **args, robust_seeds=[42, 43])
    assert result["robustness"] is None
    assert result["robustness_error"] == "robustness backend could not fit"
    assert set(result["train_idx"]).isdisjoint(result["test_idx"])
    np.testing.assert_array_equal(fit.call_args.kwargs["evaluation_idx"], result["test_idx"])
    robust.assert_called_once()


def test_explainability_report_keeps_pattern_evidence_when_coefficients_unavailable(monkeypatch):
    from unittest.mock import Mock

    from hugiml.explainability import HUGPatternExplainer

    X = pd.DataFrame({"x": np.linspace(-4, 4, 70), "z": np.cos(np.arange(70))})
    y = (X.x > 0).astype(int)
    model = HUGIMLClassifier(L=1, topK=9, n_jobs=1, augmented_pair_transforms=False).fit(X, y)
    failure = Mock(side_effect=NotImplementedError("inspection not available"))
    monkeypatch.setattr(model, "feature_importances", failure)
    monkeypatch.setattr(model, "get_model_composition", failure)
    monkeypatch.setattr(model, "explain_augmented_pair_effects", failure)
    report = HUGPatternExplainer(model).generate_report(top_n=2)
    assert len(report.top_patterns) == 2
    assert all(row["support_type"] == "pattern_support" for row in report.top_patterns)
    assert report.model_composition["n_patterns_mined"] == len(model.patterns_)
    assert all("coefficient" not in row for row in report.top_patterns)


def test_adaptive_binning_reads_float_codes_from_older_native_wheels(monkeypatch):
    from hugiml import _classifier_binning

    X = pd.DataFrame({"x": [-2.0, np.nan, 1.0, 2.0], "cat": ["a", "a", "b", "b"]})
    y = np.array([0, 1, 1, 1])
    expected = HUGIMLClassifier(b_candidates=[2], n_jobs=1)
    expected._resolve_col_meta(X)
    reference = expected._apply_adaptive_binning_cpp_impl(X, y)
    core = _classifier_binning._core

    def legacy_select(*args, **kwargs):
        actual = core.select_adaptive_bins(*args, **kwargs)
        return SimpleNamespace(
            cols=actual.cols,
            n_num_cols=actual.n_num_cols,
            num_col_indices=actual.num_col_indices,
            get_X_codes=actual.get_X_codes,
        )

    monkeypatch.setattr(
        _classifier_binning, "_core", SimpleNamespace(select_adaptive_bins=legacy_select)
    )
    loaded = HUGIMLClassifier(b_candidates=[2], n_jobs=1)
    loaded._resolve_col_meta(X)
    legacy_frame = loaded._apply_adaptive_binning_cpp_impl(X, y)
    pd.testing.assert_frame_equal(legacy_frame, reference)
    assert np.isnan(legacy_frame.loc[1, "x"])
    np.testing.assert_array_equal(loaded._bin_edges_["x"], expected._bin_edges_["x"])


@pytest.mark.parametrize("fails", [False, True])
def test_tracing_failure_does_not_change_prediction_result_or_exception(monkeypatch, fails):
    from contextlib import nullcontext
    from unittest.mock import Mock

    from hugiml.telemetry import HUGIMLMetrics, HUGIMLTracer, instrument_classifier

    result = np.array([[0.3, 0.7]])
    predict_proba = Mock(
        return_value=result, side_effect=ValueError("bad input") if fails else None
    )
    classifier = SimpleNamespace(
        predict_proba=predict_proba, predict=Mock(return_value=[1]), patterns_=[]
    )
    span = SimpleNamespace(
        set_attribute=Mock(side_effect=RuntimeError("attribute rejected")),
        record_exception=Mock(side_effect=RuntimeError("exception rejected")),
    )
    monkeypatch.setattr(HUGIMLTracer, "span", lambda *args, **kwargs: nullcontext(span))
    monkeypatch.setattr(HUGIMLMetrics, "_init", Mock())
    metrics = Mock()
    monkeypatch.setattr(HUGIMLMetrics, "record_prediction", metrics)
    monitor = instrument_classifier(classifier, model_id="model")
    if fails:
        with pytest.raises(ValueError, match="bad input"):
            monitor.predict_proba([[1]])
        span.record_exception.assert_called_once()
        assert metrics.call_args.kwargs["n_samples"] == 0
    else:
        assert monitor.predict_proba([[1]]) is result
        span.set_attribute.assert_called_once()
        assert metrics.call_args.kwargs["mean_confidence"] == pytest.approx(0.7)
    assert metrics.call_args.kwargs["success"] is not fails
    assert monitor.predict([[1]]) == [1]


def test_cv_without_full_refit_keeps_first_fold_training_scope():
    X = pd.DataFrame({"x": np.linspace(-5.0, 5.0, 80), "z": np.cos(np.arange(80))})
    y = (X.x > 0).astype(int).to_numpy()
    result = HUGIMLClassifier.tune(
        X,
        y,
        param_grid={"L": [1], "topK": [9]},
        refit=False,
        base_params={"n_jobs": 1, "augmented_pair_transforms": False},
        cv=2,
        return_dataframe=False,
        refit_n_jobs=1,
        use_fast_path=False,
    )
    assert isinstance(result.results_, list)
    assert result.best_params_["n_jobs"] == 1
    assert result.best_estimator_.x_train_hup_.shape[0] == len(result.cv_splits_[0][0])
    assert result.best_estimator_.predict_proba(X.iloc[:4]).shape == (4, 2)


def test_fast_grid_zero_pattern_candidate_uses_training_prior():
    X = pd.DataFrame({"x": np.linspace(-5.0, 5.0, 80), "z": np.cos(np.arange(80))})
    y = (np.arange(80) % 3 == 0).astype(int)
    result = HUGIMLClassifier.fast_grid_tune(
        X.iloc[:60],
        y[:60],
        X.iloc[60:],
        y[60:],
        param_grid={"L": [2], "topK": [9], "G": [100.0]},
        base_params={
            "n_jobs": 1,
            "augmented_pair_transforms": False,
            "feature_mode": "patterns_only",
        },
        refit_full=False,
        return_results=True,
    )
    model = result["best_model"]
    assert model.fallback_strategy_ == "constant_prior"
    np.testing.assert_allclose(model.predict_proba(X.iloc[60:61])[0], np.bincount(y[:60]) / 60)
    assert result["best_score"] == pytest.approx(0.5)


def test_legacy_classifier_state_restores_configuration_and_predictions():
    from hugiml.serialization import MIN_SCHEMA_VERSION

    X = pd.DataFrame({"x": np.linspace(-4, 4, 60), "z": np.cos(np.arange(60))})
    y = (X.x > 0).astype(int)
    current = HUGIMLClassifier(
        L=1, B=4, topK=10, n_jobs=1, adaptive_binning=False, augmented_pair_transforms=False
    ).fit(X, y)
    state = current.__getstate__()
    defaults = {
        "adaptive_binning": False,
        "adaptive_binning_sample_frac": False,
        "adaptive_binning_sample_random_state": 42,
        "b_candidates": None,
        "min_marginal_gain_ratio": 0.02,
        "use_hotpath": True,
        "augmented_pair_transforms": True,
        "topk_budget_strict": False,
        "dense_downstream_max_width": 200,
        "execution_mode": "audit",
        "lr_solver": "auto",
        "max_mining_seconds": None,
        "mining_degradation_policy": "allow",
        "mining_audit_log_": [],
        "augmented_pair_mode": "interaction_information",
        "ii_partner_size": None,
        "aug_feature_size": 10,
        "max_pair_features": 10,
        "augmented_pair_max_features": None,
        "augmented_pair_transforms_": [],
        "augmented_pair_selected_features_": [],
        "_original_feature_mask_downstream_": None,
        "_original_selected_feature_names_downstream_": None,
        "binary_categorical_cols_": [],
        "_strict_topk_applied_during_construction_": False,
        "_missing_col_edges_": {},
        "_adaptive_code_label_map_": {},
        "fallback_active_": False,
    }
    for name in defaults:
        state.pop(name, None)
    state["_schema_version_"] = MIN_SCHEMA_VERSION
    restored = HUGIMLClassifier.__new__(HUGIMLClassifier)
    restored.__setstate__(state)
    for name, default in defaults.items():
        assert getattr(restored, name) == default
    np.testing.assert_allclose(restored.predict_proba(X), current.predict_proba(X))


def test_legacy_state_rejects_unsupported_schema():
    from hugiml.exceptions import HUGIMLVersionError
    from hugiml.serialization import MIN_SCHEMA_VERSION

    restored = HUGIMLClassifier.__new__(HUGIMLClassifier)
    with pytest.raises(HUGIMLVersionError, match="too old"):
        restored.__setstate__({"_schema_version_": MIN_SCHEMA_VERSION - 1})


@pytest.mark.parametrize(
    ("scope", "matrix", "message"),
    [
        ("unknown", [], "feature_scope must be"),
        ("all", [0, 1], "two-dimensional"),
        ("all", [[0, 1]], "width does not match"),
    ],
)
def test_shap_rejects_misaligned_downstream_layout(scope, matrix, message):
    from hugiml.explainability import compute_shap_values

    classifier = SimpleNamespace(
        get_downstream_features=lambda: ["pattern:x"],
        transform=lambda X: np.asarray(matrix),
    )
    with pytest.raises((ValueError, RuntimeError), match=message):
        compute_shap_values(classifier, [[0]], feature_scope=scope)


def test_causal_role_metadata_locks_uploaded_dataset_and_evicts_old_cache_entry(monkeypatch):
    import json
    from base64 import b64encode
    from collections import OrderedDict

    pytest.importorskip("dash")
    pytest.importorskip("dash_bootstrap_components")
    from hugiml.causal_dashboard import dash_app
    from hugiml.causal_dashboard.data import load_metadata_template

    monkeypatch.setitem(dash_app._STATE, "datasets", OrderedDict())
    monkeypatch.setattr(dash_app, "_MAX_DATASETS", 1)
    metadata = load_metadata_template()
    treatment, outcome = metadata["treatment"], metadata["outcome"]
    columns = {treatment, outcome, *metadata.get("adjustment_set", [])}
    columns.update(node["id"] for node in metadata.get("dag", {}).get("nodes", []))
    frame = pd.DataFrame({name: [0, 1] for name in sorted(columns)})

    def upload(value):
        return "data:application/octet-stream;base64," + b64encode(value.encode()).decode()

    data = upload(frame.to_csv(index=False))
    meta = upload(json.dumps(metadata))
    first = dash_app.resolve_dataset("upload", None, data, "study.csv", meta, "study.json")
    second = dash_app.resolve_dataset("upload", None, data, "study.csv", meta, "study.json")
    assert second["treatment_options"] == [treatment]
    assert second["outcome_options"] == [outcome]
    assert second["metadata_backed"]
    assert first["key"] != second["key"]
    assert list(dash_app._STATE["datasets"]) == [second["key"]]


def test_all_categorical_fit_disables_generated_numeric_pairs():
    from hugiml.exceptions import HUGIMLWarning

    X = pd.DataFrame({"group": ["one", "two"] * 32, "other": ["a", "b", "c", "d"] * 16})
    y = np.tile([0, 1], 32)
    with pytest.warns(HUGIMLWarning, match="no adaptive-binning IG scores"):
        model = HUGIMLClassifier(L=2, topK=10, n_jobs=1, augmented_pair_transforms=True).fit(X, y)
    assert model.augmented_pair_config_["reason"] == "missing_ig_scores"
    assert not model.augmented_pair_transforms_enabled_
    np.testing.assert_array_equal(model.predict(X), y)


@pytest.mark.parametrize("rounds", [None, "invalid", 3])
def test_xgboost_adapter_falls_back_when_round_metadata_is_unusable(rounds):
    import json

    from hugiml.compute_complexity import get_instance_inspection_units

    stump = json.dumps(
        {"nodeid": 0, "children": [{"nodeid": 1, "leaf": 0.2}, {"nodeid": 2, "leaf": 0.0}]}
    )
    model = SimpleNamespace(
        get_dump=lambda dump_format: [stump, stump],
        best_iteration=0,
        apply=lambda X: np.array([[1, 2], [1, 1]]),
    )
    if rounds is not None:
        model.num_boosted_rounds = lambda: rounds
    X = [[0], [1]]
    assert get_complexity(model, mode="model units") == 2
    np.testing.assert_array_equal(get_instance_inspection_units(model, X), [1, 2])


def test_xgboost_adapter_supports_apply_without_iteration_range():
    import json

    from hugiml.compute_complexity import get_instance_inspection_units

    stump = json.dumps(
        {"nodeid": 0, "children": [{"nodeid": 1, "leaf": 0.2}, {"nodeid": 2, "leaf": 0.0}]}
    )
    model = SimpleNamespace(
        get_dump=lambda dump_format: [stump, stump],
        best_iteration=0,
        num_boosted_rounds=lambda: 2,
        apply=lambda X: np.array([1, 2]),
    )
    assert get_complexity(model, mode="model units") == 1
    np.testing.assert_array_equal(get_instance_inspection_units(model, [[0], [1]]), [1, 0])


@pytest.mark.parametrize(
    "atoms",
    [
        ["unsupported atom"],
        [{"operator": "equals", "value": "low"}],
        [{"feature": "x", "operator": "interval", "lower": "invalid", "upper": 2}],
        [{"feature": "x", "operator": "unknown"}],
    ],
)
def test_rpte_alias_matching_does_not_guess_malformed_provenance(atoms):
    name = "pattern:x=low"
    assert rpte._pattern_atom_signature(name, {name: {"atoms": atoms}}) is None
    assert rpte._leaf_pattern_signature([(name, 0.5, True)], {name: {"atoms": atoms}}) is None


def test_rpte_pattern_alias_signature_normalizes_numeric_values():
    name = "pattern:x=1.00"
    parsed = rpte._pattern_atom_signature(name, {})
    equivalent = rpte._pattern_atom_signature(
        name, {name: {"atoms": [{"feature": "x", "operator": "equals", "value": 1}]}}
    )
    assert parsed == equivalent == (("equals", "x", "number", 1.0),)
    assert rpte._normalized_atom_value("NaN") == ("text", "NaN")
    assert rpte._pattern_atom_signature("pattern:opaque legacy marker", {}) is None
    assert rpte._leaf_pattern_signature([(name, 0.5, False)], {}) is None


def test_shap_reports_optional_explainer_failure(monkeypatch):
    import sys
    from unittest.mock import Mock

    from hugiml.explainability import compute_shap_values

    X = pd.DataFrame({"x": np.linspace(-4, 4, 70), "z": np.cos(np.arange(70))})
    y = (X.x > 0).astype(int)
    model = HUGIMLClassifier(L=1, topK=9, n_jobs=1, augmented_pair_transforms=False).fit(X, y)
    approximate = Mock(side_effect=RuntimeError("SHAP unavailable for estimator"))
    monkeypatch.setitem(
        sys.modules,
        "shap",
        SimpleNamespace(
            LinearExplainer=Mock(side_effect=ValueError("unsupported")), KernelExplainer=approximate
        ),
    )
    with pytest.warns(RuntimeWarning, match="SHAP computation failed"):
        assert compute_shap_values(model, X.iloc[:6], background_samples=2) is None
    assert approximate.call_args.args[1].shape[0] == 2


def test_rpte_rule_render_distinguishes_fallback_and_constant_terms():
    from hugiml.rpte_interpretability import format_rpte_rule_tree

    rows = [
        {
            "class": 1,
            "backend": "raw_hugiml_features",
            "downstream_feature": "orig:x",
            "final_logistic_coefficient": 0.5,
            "support_count": 12,
            "fallback_status": "no split",
        },
        {
            "class": 0,
            "backend": "constant",
            "support_rate": 0.5,
            "final_logistic_coefficient": None,
            "newton_leaf_value": -0.25,
            "fallback_status": "no representation",
        },
    ]
    report = format_rpte_rule_tree(rows, detail_level="full", include_generation_details=True)
    assert "Class 1 | Direct source fallback" in report
    assert "Class 0 | Constant representation" in report
    assert "support=n=12" in report
    assert "support=50.0%" in report
    assert "odds xN/A" in report
    assert "tree-generation value=-0.25" in report
    assert "backend status=no representation" in report


@pytest.mark.parametrize("missing", ["source mask", "name mask", "fit matrix"])
def test_downstream_schema_checks_reject_inconsistent_canonicalization(missing):
    X = pd.DataFrame({"x": np.linspace(-4, 4, 60), "z": np.cos(np.arange(60))})
    y = (X.x > 0).astype(int)
    model = HUGIMLClassifier(L=1, topK=10, n_jobs=1, augmented_pair_transforms=False).fit(X, y)
    original = model.x_train_downstream_
    if missing == "fit matrix":
        with pytest.raises(RuntimeError, match="matrix does not match source metadata"):
            model._apply_lr_source_policy_fit(original[:, :0])
    else:
        model._downstream_lr_canonical_mask_ = np.zeros(0, dtype=bool)
        operation, text = (
            (model._get_downstream_feature_source_sets, "feature schema")
            if missing == "source mask"
            else (model._get_downstream_feature_names, "feature schema")
        )
        with pytest.raises(RuntimeError, match=text):
            operation()


def test_prediction_budget_can_complete_ndarray_and_preserves_full_result(monkeypatch):
    from unittest.mock import Mock

    from hugiml import _classifier_training

    X = np.column_stack([np.linspace(-4, 4, 160), np.cos(np.arange(160))])
    y = (X[:, 0] > 0).astype(int)
    model = HUGIMLClassifier(L=1, topK=10, n_jobs=1, augmented_pair_transforms=False).fit(X, y)
    expected = model.predict_proba(X)
    model.max_predict_ms = 10
    model.monitor = Mock()
    monkeypatch.setattr(_classifier_training, "time", SimpleNamespace(perf_counter=lambda: 1.0))
    np.testing.assert_allclose(model.predict_proba(X), expected)
    np.testing.assert_allclose(model.monitor.record.call_args.args[0], expected)


def test_adaptive_inspection_reports_when_it_has_no_fitted_quantiles():
    X = pd.DataFrame({"x": np.linspace(-5.0, 5.0, 60)})
    y = (X.x > 0).astype(int)
    model = HUGIMLClassifier(
        L=1, B=4, topK=10, n_jobs=1, adaptive_binning=False, augmented_pair_transforms=False
    ).fit(X, y)
    with pytest.raises(RuntimeError, match="only available when adaptive_binning=True"):
        model._check_adaptive_fitted("audit")
    model.adaptive_binning = True
    model.per_feature_b_ = {}
    with pytest.raises(RuntimeError, match="requires per_feature_b_"):
        model._check_adaptive_fitted("audit")


def test_archive_size_limit_refuses_oversized_valid_model(tmp_path, monkeypatch):
    from hugiml.exceptions import HUGIMLSerializationError
    from hugiml.serialization import load_model, save_model

    X = pd.DataFrame({"x": np.linspace(-4, 4, 64)})
    y = (X.x > 0).astype(int)
    model = HUGIMLClassifier(L=1, topK=10, n_jobs=1, augmented_pair_transforms=False).fit(X, y)
    path = tmp_path / "model.hugiml"
    save_model(model, path)
    monkeypatch.setenv("HUGIML_MODEL_MAX_BYTES", "1")
    with pytest.raises(HUGIMLSerializationError, match="Expanded model exceeds"):
        load_model(path)


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"treatment": ""}, "non-empty string"),
        ({"outcome": "T"}, "different columns"),
        ({"adjustment_set": "x"}, "list of column names"),
        ({"adjustment_set": ["T"]}, "cannot be members"),
        ({"nodes": {}}, "nodes and edges must be lists"),
        ({"nodes": [{"id": 2}]}, "requires a string id"),
        ({"nodes": [{"id": "T", "role": "unknown role"}]}, "Unsupported DAG role"),
        ({"nodes": [{"id": "T", "role": "treatment"}]}, "exactly one treatment node"),
        ({"edges": [["T"]]}, "Each DAG edge"),
        ({"edges": [["T", "T"]]}, "self-loops"),
        ({"edges": [["T", "Y"], ["T", "Y"]]}, "Duplicate DAG edge"),
    ],
)
def test_causal_metadata_rejects_invalid_graph_roles_and_edges(overrides, message):
    from hugiml.causal_dashboard.metadata import validate_causal_metadata

    meta = {
        "treatment": "T",
        "outcome": "Y",
        "adjustment_set": ["x"],
        "nodes": [{"id": "T", "role": "treatment"}, {"id": "Y", "role": "outcome"}],
        **overrides,
    }
    with pytest.raises(ValueError, match=message):
        validate_causal_metadata(meta, ["T", "Y", "x"])


@pytest.mark.parametrize(
    ("operation", "treatment", "outcome", "covariates", "message"),
    [
        ("diagnostic_summary", "T", "T", ["x"], "different columns"),
        ("diagnostic_summary", "T", "Y", ["Y"], "cannot be adjustment"),
        ("diagnostic_summary", "T", "Y", [], "at least one adjustment"),
        ("balance_frame", "missing", None, ["x"], "Treatment column"),
        ("balance_frame", "T", None, ["missing"], "Missing adjustment"),
        ("propensity_scores", "missing", None, ["x"], "Treatment column"),
        ("propensity_scores", "T", None, ["missing"], "Missing adjustment"),
        ("propensity_scores", "T", None, [], "At least one pre-treatment"),
    ],
)
def test_causal_diagnostics_validate_study_roles(
    operation, treatment, outcome, covariates, message
):
    from hugiml.causal_dashboard import diagnostics

    frame = pd.DataFrame({"T": [0, 0, 1, 1], "Y": [1, 0, 1, 0], "x": [0, 2, 3, 4]})
    roles = (
        (treatment, outcome, covariates, "observational")
        if outcome is not None
        else (treatment, covariates)
    )
    with pytest.raises(ValueError, match=message):
        getattr(diagnostics, operation)(frame, *roles)


def test_causal_balance_reports_unavailable_numeric_comparison():
    from hugiml.causal_dashboard.diagnostics import balance_frame

    frame = pd.DataFrame({"T": [0, 0, 1, 1], "x": [np.nan, 1, 2, 3], "constant": 4})
    result = balance_frame(frame, "T", ["x", "constant"]).set_index("Covariate")
    assert np.isnan(result.loc["x", "SMD"])
    assert result.loc["constant", "SMD"] == 0


def test_monitored_cv_recovers_when_parallel_backend_is_unavailable(monkeypatch):
    from unittest.mock import Mock

    import joblib

    X = np.column_stack([np.linspace(-5.0, 5.0, 70), np.cos(np.arange(70))])
    y = (X[:, 0] > 0).astype(int)
    model = HUGIMLClassifier(L=1, topK=8, n_jobs=1, augmented_pair_transforms=False)
    expected = model.cross_validate_monitored(X, y, cv=2)
    backend = Mock(side_effect=RuntimeError("parallel backend unavailable"))
    monkeypatch.setattr(joblib, "Parallel", backend)
    actual = model.cross_validate_monitored(X, y, cv=2)
    backend.assert_called_once()
    assert actual["test_scores"] == expected["test_scores"]
    assert len(actual["fold_metadata"]) == len(actual["fold_monitors"]) == 2


def test_legacy_audit_summary_handles_missing_drift_baseline():
    X = pd.DataFrame({"x": np.linspace(-4, 4, 64)})
    y = (X.x > 0).astype(int)
    model = HUGIMLClassifier(L=1, topK=10, n_jobs=1, augmented_pair_transforms=False).fit(X, y)
    model._drift_det = None
    assert "no baseline stored" in model.detect_drift(X)
    assert model.get_drift_psi(X) == {}
    del model.x_train_hup_
    model.__dict__.pop("_training_pattern_matrix_shape_", None)
    assert (
        model._summary_shape_text("x_train_hup_", "_training_pattern_matrix_shape_")
        == "unavailable"
    )


def test_legacy_adaptive_prediction_converts_ndarray_to_labelled_bins():
    model = HUGIMLClassifier()
    model.feature_names_in_ = ["x", "other"]
    model._bin_edges_ = {"x": np.array([-4.0, 0.0, 4.0])}
    model._adaptive_code_label_map_ = {}
    X = np.array([[1.0, 3.0], [np.nan, 2.0], [-1.0, 1.0]])
    from_frame = model._prebin_for_predict(pd.DataFrame(X, columns=["x", "other"]))
    from_array = model._prebin_for_predict(X)
    assert from_array.iloc[0, 0] == from_frame.iloc[0, 0]
    assert from_array.iloc[2, 0] == from_frame.iloc[2, 0]
    assert from_array.iloc[0, 0] != from_array.iloc[2, 0]
    assert model._prebin_for_predict(np.array([1.0, 3.0])).shape == (1, 2)


def test_predict_uses_python_pattern_builder_when_native_prediction_fails(monkeypatch):
    from unittest.mock import Mock

    from hugiml import _classifier_prediction

    X = pd.DataFrame({"x": np.linspace(-4, 4, 65), "label": np.tile(["a", "b", "c", "a", "a"], 13)})
    y = (X.x > 0).astype(int)
    model = HUGIMLClassifier(L=2, topK=10, n_jobs=1, augmented_pair_transforms=False).fit(X, y)
    prediction_data = X.iloc[:8].copy()
    prediction_data.loc[0, "label"] = "new"
    prediction_data.loc[1, "label"] = None
    expected = model.predict_proba(prediction_data)
    build = Mock(side_effect=RuntimeError("native predict unavailable"))
    monkeypatch.setattr(
        _classifier_prediction, "_core", SimpleNamespace(build_test_matrix_csr=build)
    )
    np.testing.assert_allclose(model.predict_proba(prediction_data), expected)
    build.assert_called_once()


def test_causal_dashboard_rank_tooltip_falls_back_to_quick_grid():
    pytest.importorskip("dash")
    pytest.importorskip("dash_bootstrap_components")
    from hugiml.causal_dashboard import dash_app

    app = dash_app.create_app()
    tooltip = next(
        entry["callback"].__wrapped__
        for entry in app.callback_map.values()
        if entry["callback"].__wrapped__.__name__ == "_hug_grid_tooltip"
    )
    unknown, unknown_baseline = tooltip("unknown")
    quick, quick_baseline = tooltip("quick")
    assert str(unknown) == str(quick)
    assert str(unknown_baseline) == str(quick_baseline)


def test_complexity_reports_empty_linear_design_for_prior_fallback(monkeypatch):
    from unittest.mock import Mock

    from hugiml import _classifier_training
    from hugiml.compute_complexity import get_instance_inspection_units

    X = pd.DataFrame({"x": np.linspace(-4, 4, 68), "z": np.cos(np.arange(68))})
    y = (X.x > 0).astype(int)
    monkeypatch.setattr(_classifier_training._core, "mine_patterns", Mock(return_value=[]))
    model = HUGIMLClassifier(
        L=2, topK=10, n_jobs=1, use_hotpath=False, augmented_pair_transforms=False
    ).fit(X, y)
    assert get_complexity(model, mode="model units") == 0
    assert get_complexity(model, mode="model inspection units") == 0
    np.testing.assert_array_equal(get_instance_inspection_units(model, X.iloc[:3]), [0, 0, 0])


@pytest.mark.parametrize("max_size", [None, 25, 500])
def test_automatic_topk_respects_combinations_and_cap(max_size):
    import math

    n = max_size if max_size is not None else 100
    model = HUGIMLClassifier(topK=-1, L=-1)
    expected = min(20000, sum(math.comb(n, k) for k in range(1, 7)))
    assert model._effective_topK_total(max_size) == expected
    model.set_params(L=2)
    assert model._effective_topK_total(max_size) == min(20000, math.comb(n, 2))


def test_hybrid_legacy_width_hint_applies_without_public_parameter():
    model = HUGIMLClassifier(feature_mode="original_plus_patterns")
    del model.dense_downstream_max_width
    model._dense_downstream_max_width_ = 3
    assert model._should_use_dense_downstream(3)
    assert not model._should_use_dense_downstream(4)
    model._dense_downstream_max_width_ = True
    assert model._dense_downstream_width_threshold() == 200
    model._dense_downstream_max_width_ = "invalid"
    assert model._dense_downstream_width_threshold() == 200


def test_non_linear_model_summary_displays_unavailable_coefficients():
    from sklearn.tree import DecisionTreeClassifier

    X = pd.DataFrame({"x": np.linspace(-4, 4, 64), "z": np.cos(np.arange(64))})
    y = (X.x > 0).astype(int)
    model = HUGIMLClassifier(
        L=1,
        topK=9,
        n_jobs=1,
        adaptive_binning=False,
        augmented_pair_transforms=False,
        base_estimator=DecisionTreeClassifier(max_depth=2),
    ).fit(X, y)
    summary = model.model_summary()
    assert "non-LR downstream estimator" in summary
    assert "64 samples" in summary


def test_optional_inspection_bookkeeping_does_not_block_model_fit(monkeypatch):
    from unittest.mock import Mock

    X = pd.DataFrame({"x": np.linspace(-4, 4, 64), "z": np.cos(np.arange(64))})
    y = (X.x > 0).astype(int)
    model = HUGIMLClassifier(L=1, topK=9, n_jobs=1, augmented_pair_transforms=False)
    failure = Mock(side_effect=RuntimeError("optional metadata unavailable"))
    monkeypatch.setattr(model, "_pattern_support_lookup", failure)
    monkeypatch.setattr(model, "_pattern_audit_lookup_by_label", failure)
    model.fit(X, y)
    assert np.isnan(model._downstream_pattern_support_).all()
    np.testing.assert_allclose(model.predict_proba(X).sum(axis=1), 1)


def test_legacy_prebinned_patterns_reconstruct_native_codes(monkeypatch):
    from unittest.mock import Mock

    from hugiml import _classifier_prediction

    X = pd.DataFrame({"x": np.linspace(-4, 4, 68), "z": np.cos(np.arange(68))})
    y = (X.x > 0).astype(int)
    model = HUGIMLClassifier(L=2, topK=10, n_jobs=1, augmented_pair_transforms=False).fit(X, y)
    test = X.iloc[:10].copy()
    test.loc[0, "x"] = np.nan
    expected = model.transform_patterns(test)
    monkeypatch.delattr(model, "_adaptive_precoded_features_")
    monkeypatch.setattr(model.td_, "_cpp_is_precoded", [])
    build = Mock(side_effect=RuntimeError("native predict unavailable"))
    monkeypatch.setattr(
        _classifier_prediction, "_core", SimpleNamespace(build_test_matrix_csr=build)
    )
    np.testing.assert_array_equal(model.transform_patterns(test).toarray(), expected.toarray())


@pytest.mark.parametrize("refit_full", [False, True])
def test_fast_tune_prior_fallback_scores_non_auc_objectives(refit_full):
    X = pd.DataFrame({"x": np.linspace(-4, 4, 68), "z": np.cos(np.arange(68))})
    y = (np.arange(68) % 4 == 0).astype(int)
    result = HUGIMLClassifier.fast_grid_tune(
        X.iloc[:50],
        y[:50],
        X.iloc[50:],
        y[50:],
        param_grid={"L": [2], "topK": [9], "G": [100.0]},
        base_params={"n_jobs": 1, "augmented_pair_transforms": False},
        scoring="accuracy",
        refit_full=refit_full,
    )
    assert result["best_model"].fallback_strategy_ == "constant_prior"
    assert result["best_score"] == pytest.approx(float(np.mean(y[50:] == 0)))

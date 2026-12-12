from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from hugiml import HUGIMLClassifier
from hugiml.causal import CausalHUGClassifier
from hugiml.exceptions import HUGIMLDtypeDriftWarning, HUGIMLSchemaError


@pytest.fixture(scope="module")
def fitted_classifier():
    x = np.linspace(-4.0, 4.0, 100)
    X = pd.DataFrame({"amount": x, "noise": np.cos(x), "segment": np.where(x > 0, "a", "b")})
    y = (x > 0).astype(int)
    model = HUGIMLClassifier(
        B=5, L=2, topK=14, n_jobs=1, adaptive_binning=False, augmented_pair_transforms=False
    ).fit(X, y)
    return model, X, y


@pytest.mark.parametrize(
    ("columns", "diagnostic"),
    [
        (["noise", "amount", "segment"], "columns in different order"),
        (["amount", "wrong", "segment"], "missing: .*noise.*unexpected: .*wrong"),
        (["amount", "segment"], "2 features"),
    ],
)
def test_prediction_identifies_schema_mismatch(fitted_classifier, columns, diagnostic):
    model, X, _ = fitted_classifier
    with pytest.raises(HUGIMLSchemaError, match=diagnostic):
        model.predict_proba(X.assign(wrong=0)[columns])


def test_prediction_reports_categorical_dtype_drift(fitted_classifier):
    model, X, _ = fitted_classifier
    sample = X.iloc[:6].assign(segment=1)
    with pytest.warns(HUGIMLDtypeDriftWarning, match="segment.*categorical during training"):
        assert model.predict_proba(sample).shape == (6, 2)


@pytest.mark.parametrize("available_arm", [0, 1, None])
def test_causal_pattern_comparison_preserves_partial_evidence(available_arm):
    from unittest.mock import Mock

    model = CausalHUGClassifier(treatment="T")
    model.models_ = {
        arm: SimpleNamespace(
            get_pattern_info=Mock(
                return_value=[{"legacy_name": "x=low", "utility": 2.0}],
                side_effect=None if available_arm == arm else RuntimeError("audit omitted"),
            )
        )
        for arm in (0, 1)
    }
    result = model.pattern_comparison()
    if available_arm is None:
        assert list(result.columns) == ["canonical_pattern"]
        assert result.empty
    else:
        assert result["canonical_pattern"].tolist() == ["x=low"]
        assert result[f"arm{available_arm}_utility"].tolist() == [2.0]


def test_multiclass_shap_aggregation_maps_dummies_to_longest_source_prefix():
    from hugiml.explainability import aggregate_shap_to_features

    model = SimpleNamespace(
        feature_names_in_=["region", "region_code", "age"],
        _original_cat_cols_=["region", "region_code"],
        get_downstream_features=lambda: [
            "orig:region_code_A",
            "pattern:age=old",
            "augmented_pair:sum",
        ],
        get_pattern_provenance=lambda: {"pattern:age=old": {"raw_features": ["age"]}},
        get_augmented_pair_transforms=lambda: [{"name": "sum", "inputs": ["region", "age"]}],
    )
    values = np.broadcast_to(np.array([2.0, 3.0, 5.0])[None, :, None], (2, 3, 3))
    assert aggregate_shap_to_features(values, model) == {
        "region": 5.0,
        "region_code": 2.0,
        "age": 8.0,
    }
    with pytest.raises(ValueError, match="complete downstream schema"):
        aggregate_shap_to_features(np.zeros((2, 2, 3)), model)
    assert aggregate_shap_to_features(values[:, 1:2], model, allow_incomplete=True)["age"] == 3.0


def test_high_cardinality_target_mean_falls_back_to_frequency_and_keeps_numeric_data():
    from hugiml.multiclass import apply_encoding, encode_high_cardinality

    frame = pd.DataFrame({"cat": ["a", "a", "b", "c"], "numeric": np.arange(4)})
    with pytest.warns(UserWarning, match="Falling back to frequency"):
        encoded, mapping = encode_high_cardinality(frame, threshold=2)
    assert encoded["cat"].tolist() == [0.5, 0.5, 0.25, 0.25]
    assert encoded["numeric"].equals(frame["numeric"])
    test = pd.DataFrame({"cat": ["future", "b", None], "numeric": [7, 8, 9]})
    encoded = apply_encoding(test, {**mapping, "unused": {}}, fill_value=-1)
    assert encoded["cat"].tolist() == [-1, 0.25, -1]
    assert test["cat"].iloc[:2].tolist() == ["future", "b"]
    assert pd.isna(test["cat"].iloc[2])


def test_ordinal_high_cardinality_encoding_has_stable_order():
    from hugiml.multiclass import apply_encoding, encode_high_cardinality

    frame = pd.DataFrame({"cat": ["b", "c", "a", None]})
    encoded, mapping = encode_high_cardinality(frame, threshold=2, method="ordinal")
    assert mapping == {"cat": {"a": 0, "b": 1, "c": 2}}
    assert encoded["cat"].tolist() == [1, 2, 0, 0]
    assert apply_encoding(frame, mapping, fill_value=-1)["cat"].tolist() == [1, 2, 0, -1]


@pytest.fixture(scope="module")
def fitted_rpte():
    from hugiml.rpte_bounded_lookahead_leafwise import LeafWiseBoundedLookaheadRPTEFeatureLR

    rng = np.random.default_rng(54)
    X = pd.DataFrame(rng.normal(size=(180, 5)), columns=list("abcde"))
    y = (X.a + X.b * 0.3 > 0).astype(int).to_numpy()
    model = HUGIMLClassifier(
        B=5,
        L=1,
        topK=18,
        feature_mode="original_plus_patterns",
        n_jobs=1,
        augmented_pair_transforms=False,
        base_estimator=LeafWiseBoundedLookaheadRPTEFeatureLR(
            n_estimators=2,
            depth=2,
            enable_lookahead=False,
            random_state=42,
        ),
    ).fit(X, y)
    head = model.model_.named_steps["clf"]
    assert head.direct_input_indices_.size
    return model, X, y


@pytest.mark.parametrize(
    ("case", "message"),
    [
        ("empty", "Specify at least one"),
        ("missing", "not retained RPTE direct terms"),
        ("labels", "every fitted class"),
        ("unstable", "no stable feature names"),
        ("already edited", "Use a separate editor"),
    ],
)
def test_rpte_direct_term_refit_validates_before_modifying_model(
    fitted_rpte, monkeypatch, case, message
):
    from hugiml.pruning import PatternEditor

    model, X, y = fitted_rpte
    head = model.model_.named_steps["clf"]
    terms = [head.hugiml_feature_names[head.direct_input_indices_[0]]]
    comparison = model.predict_proba(X)
    editor = PatternEditor(model)
    if case == "empty":
        terms = []
    elif case == "missing":
        terms = ["unknown"]
    elif case == "labels":
        y = np.zeros_like(y)
    elif case == "unstable":
        monkeypatch.setattr(
            editor._working_clf.model_.named_steps["clf"], "hugiml_feature_names", []
        )
    else:
        editor.remove([0], reason="remove selected pattern")
    with pytest.raises((RuntimeError, ValueError), match=message):
        editor.refit_rpte_direct_terms(X, y, terms)
    np.testing.assert_allclose(model.predict_proba(X), comparison)


def test_direct_term_refit_rejects_a_linear_head(fitted_classifier):
    from hugiml.pruning import PatternEditor

    model, X, y = fitted_classifier
    with pytest.raises(ValueError, match="fitted, uncalibrated RPTE"):
        PatternEditor(model).refit_rpte_direct_terms(X, y, ["orig:amount"])


def test_legacy_prefixed_pipeline_arrays_restore_logistic_predictions():
    from sklearn.linear_model import LogisticRegression

    from hugiml.serialization import _deserialize_pipeline

    X = np.array([[-2.0], [-1.0], [1.0], [2.0]])
    y = [0, 0, 1, 1]
    fitted = LogisticRegression().fit(X, y)
    config = {
        "steps": [
            {
                "name": "clf",
                "estimator": {
                    "class": "sklearn.linear_model.LogisticRegression",
                    "n_features_in_": 1,
                    "n_iter_list": fitted.n_iter_.tolist(),
                },
            }
        ]
    }
    arrays = {
        "clf__coef_": fitted.coef_,
        "clf__intercept_": fitted.intercept_,
        "clf__classes_": fitted.classes_,
        "clf__n_iter_": fitted.n_iter_,
    }
    restored = _deserialize_pipeline(config, arrays)
    np.testing.assert_allclose(restored.predict_proba(X), fitted.predict_proba(X))


def test_relaxed_survivor_selection_omits_categorical_and_no_finite_columns():
    X = pd.DataFrame({"group": ["a", "b", "a", "b"], "unobserved": [np.nan] * 4})
    model = HUGIMLClassifier()
    model._resolve_col_meta(X)
    assert model._select_interaction_relaxed_survivors_from_frame(X, np.array([0, 1, 0, 1])) == (
        [],
        [],
    )


def test_relaxed_survivor_selection_requires_native_support(monkeypatch):
    from hugiml import _classifier_binning
    from hugiml.exceptions import HUGIMLParamError

    monkeypatch.setattr(_classifier_binning, "_CORE_AVAILABLE", False)
    model = HUGIMLClassifier()
    with pytest.raises(
        HUGIMLParamError, match="requires .*select_interaction_information_features"
    ):
        model._select_interaction_relaxed_survivors_from_frame(
            np.zeros((4, 2)), np.array([0, 1, 0, 1])
        )


@pytest.mark.parametrize(
    ("names", "expected"),
    [(None, ["col0", "col1"]), (["x"], ["col0", "col1"]), (["x", "y"], ["x", "y"])],
)
def test_binning_frame_preserves_explicit_labels_for_single_row(names, expected):
    model = HUGIMLClassifier()
    frame = model._frame_from_input(np.array([3, 4]), names)
    assert list(frame) == expected
    assert frame.shape == (1, 2)
    assert frame.iloc[0].tolist() == [3, 4]


def test_adaptive_binning_serial_fallback_preserves_short_column_edges(monkeypatch):
    from unittest.mock import Mock

    import joblib

    model = HUGIMLClassifier(b_candidates=[2, 4, 6], n_jobs=1)
    X = pd.DataFrame(
        {"normal": np.linspace(-3, 3, 40), "short": [np.nan] * 36 + [0.0, 1.0, 2.0, 3.0]}
    )
    y = np.tile([0, 1], 20)
    model._resolve_col_meta(X)
    first = model._apply_adaptive_binning(X, y)
    assert model.ig_scores_["short"] == {2: 0.0, 4: 0.0, 6: 0.0}
    backend = Mock(side_effect=RuntimeError("parallel backend unavailable"))
    monkeypatch.setattr(joblib, "Parallel", backend)
    second = model._apply_adaptive_binning(X, y)
    pd.testing.assert_frame_equal(first, second)
    assert second["short"].isna().sum() == 36
    backend.assert_called_once()


def test_pattern_provenance_returns_empty_for_missing_legacy_labels(fitted_classifier, monkeypatch):
    from unittest.mock import Mock

    model, _, _ = fitted_classifier
    assert model.get_pattern_provenance()
    with monkeypatch.context() as temporary:
        temporary.setattr(model, "get_hug_features", Mock(side_effect=AttributeError("no labels")))
        assert model.get_pattern_provenance() == {}
    monkeypatch.setattr(model, "_get_downstream_feature_names", lambda: [])
    monkeypatch.setattr(model, "get_hug_features", lambda: [])
    assert model.get_pattern_provenance() == {}


def test_pattern_provenance_retains_present_atom_in_legacy_representation():
    model = HUGIMLClassifier()
    model.model_ = object()
    model.patterns_ = [SimpleNamespace(items=[1, 2, 3])]
    model.td_ = SimpleNamespace(item_map={1: "amount", 2: "segment=b", 3: ""})
    model._get_downstream_feature_names = lambda: ["pattern:amount, segment=b, "]
    result = model.get_pattern_provenance()["pattern:amount, segment=b, "]
    assert result["raw_features"] == ["amount", "segment"]
    assert result["atoms"] == [
        {"feature": "amount", "operator": "present"},
        {"feature": "segment", "operator": "equals", "value": "b"},
    ]


@pytest.mark.parametrize("mode", ["feature_type", "support"])
def test_pattern_removal_rejects_invalid_selection(fitted_classifier, mode):
    from hugiml.pruning import PatternEditor

    model, _, _ = fitted_classifier
    editor = PatternEditor(model)
    if mode == "feature_type":
        before = editor.list_patterns()
        with pytest.warns(UserWarning, match="no patterns matched"):
            editor.remove_by_keyword("no-pattern-could-match")
        pd.testing.assert_frame_equal(editor.list_patterns(), before)
    else:
        del editor._working_clf.x_train_hup_
        with pytest.raises(RuntimeError, match="cannot filter by support"):
            editor.remove_low_support(0.1)


def test_complexity_summarizes_retained_rpte_after_direct_term_refit(fitted_rpte):
    from hugiml.compute_complexity import get_complexity_report, get_instance_inspection_units
    from hugiml.pruning import PatternEditor

    model, X, y = fitted_rpte
    head = model.model_.named_steps["clf"]
    names = head.hugiml_feature_names
    selected = names[head.direct_input_indices_[0]]
    changed = PatternEditor(model).refit_rpte_direct_terms(X, y, [selected]).finalize()
    report = get_complexity_report(changed, X=X.iloc[:7])
    actual = get_instance_inspection_units(changed, X.iloc[:7])
    assert actual.shape == (7,)
    assert report["instance_inspection_units"]["value"] == pytest.approx(actual.mean())
    rows = changed.rpte_rule_table()
    assert all(
        row.get("downstream_feature") != selected
        for row in rows
        if row.get("backend") == "direct_hugiml_feature"
    )


def test_causal_calibrator_leaves_single_class_holdout_probabilities_bounded():
    from hugiml.causal import _ProbabilityCalibrator

    raw = np.array([0.0, 0.3, 1.0])
    calibrator = _ProbabilityCalibrator("isotonic").fit(raw, np.zeros(len(raw)))
    np.testing.assert_allclose(calibrator.predict(raw), [1e-6, 0.3, 1 - 1e-6])
    with pytest.raises(ValueError, match="calibration must be"):
        _ProbabilityCalibrator("unknown")


def test_outcome_calibration_needs_the_fitted_covariate_schema():
    from hugiml.causal import SharedSupervisedVocabulary, make_frozen_vocabulary_hug_class

    x = np.linspace(-4, 4, 40)
    X = pd.DataFrame({"x": x})
    y = (x > 0).astype(int)
    shared = SharedSupervisedVocabulary.fit(X, y)
    frozen = make_frozen_vocabulary_hug_class(shared)(n_jobs=1)
    expected = shared.prebin(X)
    pd.testing.assert_frame_equal(frozen._apply_adaptive_binning(X, 1 - y), expected)
    pd.testing.assert_frame_equal(frozen._apply_adaptive_binning_cpp(X, y), expected)


def test_trace_provider_is_optional_and_caches_the_tracer(monkeypatch):
    import sys
    from contextlib import nullcontext
    from unittest.mock import Mock

    from hugiml import telemetry

    tracer = telemetry.HUGIMLTracer
    monkeypatch.setattr(tracer, "_tracer", None)
    monkeypatch.setattr(telemetry, "_OTEL_ENABLED", True)
    monkeypatch.setitem(sys.modules, "opentelemetry", None)
    assert tracer._get_tracer() is None
    attributes = Mock()
    span = SimpleNamespace(set_attribute=attributes)
    provider = SimpleNamespace(start_as_current_span=Mock(return_value=nullcontext(span)))
    api = SimpleNamespace(get_tracer=Mock(return_value=provider))
    monkeypatch.setitem(sys.modules, "opentelemetry", SimpleNamespace(trace=api))
    assert tracer._get_tracer() is provider
    assert tracer._get_tracer() is provider
    api.get_tracer.assert_called_once_with("hugiml.classifier")
    with tracer.span("predict", {"rows": 2}) as active:
        assert active is span
    attributes.assert_called_once_with("rows", 2)


@pytest.mark.parametrize(
    "features", [pd.DataFrame([[1, 2]], columns=["same", "same"]), np.ones((1, 2))]
)
def test_prepare_xy_reports_invalid_tabular_shape(features):
    from hugiml.exceptions import HUGIMLParamError, HUGIMLWarning

    model = HUGIMLClassifier()
    if isinstance(features, pd.DataFrame):
        with pytest.warns(HUGIMLWarning, match="Duplicate column names"):
            X, y = model.prepareXy(features, [0])
        assert X.shape == (1, 2)
        assert y.tolist() == [0]
    else:
        with pytest.raises(HUGIMLParamError, match="pandas DataFrame"):
            model.prepareXy(features, [0])


def test_binning_preserves_mixed_integer_and_category_values():
    X = np.empty((4, 3), dtype=object)
    X[:] = [[1, "a", 0.1], [2, 7, 0.2], [3, None, 0.3], [4, "b", 0.4]]
    model = HUGIMLClassifier()
    numeric, category = model._to_float_array(X, np.array([False, True, False]))
    np.testing.assert_allclose(
        numeric[:, [0, 2]], np.array([[1, 0.1], [2, 0.2], [3, 0.3], [4, 0.4]])
    )
    assert category[1][[0, 1, 3]].tolist() == ["a", 7, "b"]
    assert pd.isna(category[1][2])


@pytest.mark.parametrize(
    "values",
    [
        SimpleNamespace(term_scores_=[np.array(1.0)]),
        SimpleNamespace(term_scores_=[np.array([0.1])], term_features_=[()]),
    ],
)
def test_ebm_report_requires_well_formed_term_arities(values):
    from hugiml.compute_complexity import get_complexity_report

    assert get_complexity_report(values) is None


def test_ebm_supports_scalar_term_metadata_from_adapters():
    from hugiml.compute_complexity import get_complexity_report

    model = SimpleNamespace(
        term_scores_=[np.array([0.0, 1.0]), np.array([[0.0, 1.0]])],
        term_features_=["age", (0, 1)],
    )
    report = get_complexity_report(model)
    assert report["model_inspection_units"]["term_arities"] == [1, 2]
    assert report["model_inspection_units"]["value"] == 3


def test_global_tree_complexity_is_available_without_leaf_prediction():
    from sklearn.tree import DecisionTreeClassifier

    from hugiml.compute_complexity import get_complexity_report

    tree = DecisionTreeClassifier(max_depth=1).fit([[-1], [1]], [0, 1])
    report = get_complexity_report(SimpleNamespace(tree_=tree.tree_), X=[[-1], [1]])
    assert report["model_units"]["value"] == 2
    assert not report["instance_inspection_units"]["available"]


def test_rpte_backtracking_and_prefix_stop_for_uninformative_fold():
    from hugiml.rpte_bounded_lookahead_leafwise import LeafWiseBoundedLookaheadRPTEFeatureLR

    X = np.arange(12).reshape(6, 2)
    y = np.array([0, 1, 0, 1, 0, 1])
    model = LeafWiseBoundedLookaheadRPTEFeatureLR(
        enable_lookahead=False, early_stopping=True, min_samples_leaf=10
    )
    with pytest.raises(ValueError, match="binary only"):
        model.fit(X, np.array([0, 1, 2, 0, 1, 2]))
    model.fit(X, y)
    assert model.predict_proba(X).shape == (6, 2)
    assert model.fe_.is_degenerate_


def test_float32_binning_does_not_upcast_numeric_frames():
    X = np.arange(12, dtype=np.float32).reshape(6, 2)
    model = HUGIMLClassifier()
    for data in (X, pd.DataFrame(X, columns=["a", "b"])):
        numeric, categorical = model._to_float_array(data)
        assert numeric.dtype == np.float32
        assert numeric.flags.c_contiguous
        np.testing.assert_array_equal(numeric, X)
        assert categorical == [None, None]


@pytest.mark.parametrize(
    ("count", "events", "message"), [(4, 2, "has only"), (80, 1, "minimum per outcome class")]
)
def test_causal_fit_reports_small_or_sparse_treatment_arms(count, events, message):
    control = np.repeat([0, 1], [count - events, events])
    treatment = np.tile([0, 1], 40)
    frame = pd.DataFrame(
        {
            "T": np.repeat([0, 1], [count, len(treatment)]),
            "x": np.arange(count + len(treatment)),
        }
    )
    model = CausalHUGClassifier(
        treatment="T",
        min_arm_rows=10,
        min_arm_events=3,
        param_grid={"L": [1], "topK": [8]},
        hug_base_params={"n_jobs": 1},
    )
    with pytest.raises(ValueError, match=message):
        model.fit(frame, np.r_[control, treatment])


def test_causal_predict_validates_fitted_state_and_dataframe(fitted_classifier):
    estimator, X, _ = fitted_classifier
    model = CausalHUGClassifier(treatment="T")
    with pytest.raises(RuntimeError, match="is not fitted"):
        model.effect(X)
    model.models_ = {0: estimator, 1: estimator}
    model.calibrators_ = {}
    model.covariates_ = X.columns.tolist()
    with pytest.raises(TypeError, match="pandas DataFrame"):
        model.effect(X.to_numpy())
    np.testing.assert_array_equal(model.cate(X.iloc[:4]), np.zeros(4))


def test_fitted_augmented_pair_complexity_counts_both_raw_inputs():
    from hugiml.compute_complexity import (
        _hugiml_augmented_pair_inspection_sizes,
        _hugiml_feature_inspection_size,
    )

    model = HUGIMLClassifier()
    model.augmented_pair_transforms_ = [
        {"name": "", "inputs": ["ignored"]},
        {"name": "sum", "inputs": ["income", "balance", "income", ""]},
    ]
    sizes = _hugiml_augmented_pair_inspection_sizes(model)
    assert sizes == {"sum": 2, "augmented_pair:sum": 2}
    assert (
        _hugiml_feature_inspection_size(
            model,
            "augmented_pair:sum",
            pattern_sizes={},
            augmented_pair_sizes=sizes,
        )
        == 2
    )
    assert (
        _hugiml_feature_inspection_size(
            model,
            "augmented_pair:other",
            pattern_sizes={},
            augmented_pair_sizes={},
            condition={"raw_sources": ["a", "b", "a"]},
        )
        == 2
    )


def test_model_archive_handles_no_optional_estimator_init_metadata(
    fitted_classifier, tmp_path, caplog
):
    from hugiml.serialization import load_model, save_model

    model, X, _ = fitted_classifier
    path = tmp_path / "model.hugiml"
    original = model.base_estimator
    try:
        model.base_estimator = object()
        save_model(model, path)
    finally:
        model.base_estimator = original
    restored = load_model(path)
    assert restored.base_estimator is None
    assert "non-reconstructable" in caplog.text
    np.testing.assert_allclose(restored.predict_proba(X), model.predict_proba(X))


def test_legacy_signature_requires_original_key(tmp_path, monkeypatch):
    import hashlib
    import hmac
    import pickle
    import struct

    from hugiml.exceptions import HUGIMLSerializationError
    from hugiml.serialization import load_model

    model_state = {"classes": [0, 1]}
    key = "local-test-signing-key-example-01"
    header = b"HUGI" + struct.pack("<I", 2)
    payload = pickle.dumps(model_state, protocol=4)
    tag = hmac.new(key.encode(), header + payload, hashlib.sha256).digest()
    path = tmp_path / "legacy.hugiml"
    path.write_bytes(header + tag + payload)
    monkeypatch.delenv("HUGIML_REQUIRE_MODEL_HMAC", raising=False)
    monkeypatch.delenv("HUGIML_MODEL_HMAC_KEY", raising=False)
    with pytest.raises(HUGIMLSerializationError, match="Legacy model.*signed"):
        load_model(path)
    monkeypatch.setenv("HUGIML_MODEL_HMAC_KEY", (b"x" * 32).hex())
    with pytest.raises(HUGIMLSerializationError, match="HMAC verification failed"):
        load_model(path)
    monkeypatch.setenv("HUGIML_MODEL_HMAC_KEY", key.encode().hex())
    assert load_model(path) == model_state


@pytest.mark.parametrize(
    ("data", "message"), [(b"HUGI", "Failed to read legacy model"), (b"HUGI\0\0\0\0", "too old")]
)
def test_legacy_model_envelope_validates_version(tmp_path, data, message):
    from hugiml.exceptions import HUGIMLSerializationError, HUGIMLVersionError
    from hugiml.serialization import load_model

    path = tmp_path / "legacy.hugiml"
    path.write_bytes(data)
    with pytest.raises((HUGIMLSerializationError, HUGIMLVersionError), match=message):
        load_model(path)


def test_tuning_disables_cached_path_for_unsupported_parameter_grid(fitted_classifier):
    _, X, y = fitted_classifier
    result = HUGIMLClassifier.tune(
        X,
        y,
        param_grid={"L": [1], "B": [5], "G": [0.01], "max_iter": [3, 5]}
        if False
        else {"L": [1], "convert_binary_to_categorical": [True, False]},
        base_params={"n_jobs": 1, "augmented_pair_transforms": False},
        cv=2,
    )
    assert not result.fast_path_used_
    assert result.best_score_ >= 0.9


def test_cross_validate_reports_when_no_candidate_succeeds_on_every_fold(
    fitted_classifier, monkeypatch
):
    from hugiml import _classifier_tuning
    from hugiml.exceptions import HUGIMLValidationError

    _, X, y = fitted_classifier
    scores = iter([0.6, np.nan, np.nan, 0.7])

    def evaluate(cls, train, y_train, validate, y_val, candidates, base_params, scoring):
        return {
            "cv_results": [
                {
                    "params": params,
                    "mean_test_score": next(scores),
                    "status": "ok",
                    "elapsed_seconds": 0,
                }
                for params in candidates
            ]
        }

    monkeypatch.setattr(_classifier_tuning, "_hugiml_standard_grid_tune_one_split", evaluate)
    with pytest.raises(HUGIMLValidationError, match="No tune candidate completed every"):
        HUGIMLClassifier.tune(X, y, cv=2, param_grid={"L": [1, 2]}, use_fast_path=False)


def test_refit_cannot_replace_trees_after_direct_term_edit(fitted_rpte):
    from hugiml.pruning import PatternEditor

    model, X, y = fitted_rpte
    head = model.model_.named_steps["clf"]
    selected = head.hugiml_feature_names[head.direct_input_indices_[0]]
    editor = PatternEditor(model).refit_rpte_direct_terms(X, y, [selected])
    with pytest.raises(RuntimeError, match="keep the fitted RPTE trees"):
        editor.refit(X, y)


def test_pruning_can_refit_a_new_estimator_when_optional_inspection_fails(
    fitted_classifier, monkeypatch
):
    from sklearn.linear_model import LogisticRegression

    from hugiml.pruning import PatternEditor

    model, X, y = fitted_classifier

    def unavailable(self):
        raise RuntimeError("audit statistics unavailable")

    monkeypatch.setattr(HUGIMLClassifier, "_cache_downstream_feature_metadata", unavailable)
    edited = (
        PatternEditor(model)
        .remove([0])
        .refit(X, y, estimator=LogisticRegression(C=0.23))
        .finalize()
    )
    assert edited.model_.named_steps["clf"].C == 0.23
    assert len(edited.get_hug_features()) == len(model.get_hug_features()) - 1
    np.testing.assert_allclose(edited.predict_proba(X).sum(axis=1), 1)


def test_model_accepts_old_sklearn_finite_keyword(fitted_classifier, monkeypatch):
    from sklearn.utils.validation import check_array, check_X_y

    from hugiml import _classifier_prediction, _classifier_training

    _, X, y = fitted_classifier

    def legacy(check):
        def validate(*args, **kwargs):
            if "ensure_all_finite" in kwargs:
                raise TypeError("old keyword required")
            kwargs["ensure_all_finite"] = kwargs.pop("force_all_finite")
            return check(*args, **kwargs)

        return validate

    monkeypatch.setattr(_classifier_training, "check_X_y", legacy(check_X_y))
    monkeypatch.setattr(_classifier_prediction, "check_array", legacy(check_array))
    model = HUGIMLClassifier(L=2, topK=10, n_jobs=1, augmented_pair_transforms=False).fit(X, y)
    assert model.predict_proba(X).shape == (len(X), 2)


def test_patterns_only_training_works_with_legacy_native_coo(fitted_classifier, monkeypatch):
    from hugiml import _classifier_training

    _, X, y = fitted_classifier
    core = _classifier_training._core
    from unittest.mock import Mock

    legacy_build = Mock(wraps=core.build_train_matrix)

    class CoreWithoutCsr:
        def __getattr__(self, name):
            if name == "build_train_matrix_csr":
                raise AttributeError(name)
            if name == "build_train_matrix":
                return legacy_build
            return getattr(core, name)

    options = {
        "L": 1,
        "topK": 10,
        "n_jobs": 1,
        "augmented_pair_transforms": False,
        "use_hotpath": False,
    }
    native = HUGIMLClassifier(**options).fit(X, y)
    monkeypatch.setattr(_classifier_training, "_core", CoreWithoutCsr())
    legacy = HUGIMLClassifier(**options)
    monkeypatch.setattr(
        legacy, "_deduplicate_patterns_by_coverage", lambda patterns, n_rows: (patterns, None)
    )
    legacy.fit(X, y)
    legacy_build.assert_called_once()
    np.testing.assert_allclose(legacy.predict_proba(X), native.predict_proba(X))


def test_pair_binning_falls_back_for_numeric_partners_and_short_unpaired_column(monkeypatch):
    from unittest.mock import Mock

    from hugiml import _classifier_binning

    rng = np.random.default_rng(19)
    x, z = rng.normal(size=(2, 72))
    X = pd.DataFrame({"x": x, "z": z, "short": [0.0, 1.0, 2.0] + [np.nan] * 69})
    y = ((x > 0) ^ (z > 0)).astype(int)
    model = HUGIMLClassifier(n_jobs=1, b_candidates=[2, 4, 6])
    model._resolve_col_meta(X)
    survivors = [
        {"name": "x", "best_partner": "z"},
        {"name": "z", "best_partner": "x"},
    ]
    monkeypatch.setattr(
        model, "_select_interaction_relaxed_survivors_from_frame", lambda *args: (survivors, [0, 1])
    )
    core = _classifier_binning._core
    backend = Mock(side_effect=RuntimeError("native selector stopped"))

    class CoreProxy:
        select_pair_aware_adaptive_bins = backend

        def __getattr__(self, name):
            return getattr(core, name)

    monkeypatch.setattr(_classifier_binning, "_core", CoreProxy())
    result = model._apply_pair_aware_adaptive_binning(X, y)
    backend.assert_called_once()
    assert result.shape == X.shape
    assert result["short"].isna().sum() == 69
    assert set(model.ig_scores_["short"].values()) == {0.0}
    assert model._interaction_relaxed_adaptive_evidence_["x"]["mode"] == "pair_aware"


def test_optional_metrics_errors_do_not_break_recording(monkeypatch):
    import sys
    from unittest.mock import Mock

    from hugiml import telemetry

    metrics = telemetry.HUGIMLMetrics
    monkeypatch.setattr(telemetry, "_PROM_ENABLED", True)
    monkeypatch.setattr(metrics, "_initialized", False)
    monkeypatch.setitem(sys.modules, "prometheus_client", None)
    bad_metrics = SimpleNamespace(labels=Mock(side_effect=RuntimeError("registry unavailable")))
    drift = SimpleNamespace(labels=Mock(side_effect=RuntimeError("label rejected")))
    monkeypatch.setattr(metrics, "_predictions_total", bad_metrics)
    monkeypatch.setattr(metrics, "_drift_psi", drift)
    metrics.record_prediction("case", 10, 0.01, 0.8)
    metrics.record_drift("case", {"x": 0.1, "z": 0.2})
    assert not metrics._initialized
    bad_metrics.labels.assert_called_once_with(model_id="case", status="success")
    assert [call.kwargs["feature"] for call in drift.labels.call_args_list] == ["x", "z"]


@pytest.mark.parametrize(
    ("left", "right", "expected"),
    [
        (np.ones((2, 1)), np.ones((1, 2)), False),
        (np.ones((2, 1)), np.ones((2, 1)), True),
        (np.ones((2, 1)), np.zeros((2, 1)), False),
    ],
)
def test_tuning_checks_downstream_matrix_equality_before_reusing_fit(left, right, expected):
    from hugiml._classifier_tuning import _hugiml_matrices_equal

    assert _hugiml_matrices_equal(left, right) == expected


def test_serialization_keeps_arrays_and_omits_only_failed_estimator_settings(monkeypatch, caplog):
    from unittest.mock import Mock

    from sklearn.linear_model import LogisticRegression

    from hugiml import serialization

    estimator = LogisticRegression()
    monkeypatch.setattr(LogisticRegression, "__repr__", lambda self: "LogisticRegression()")
    monkeypatch.setattr(
        estimator, "get_params", Mock(side_effect=ValueError("metadata unavailable"))
    )
    stored = serialization._json_safe_params({"B": np.array([2, 4]), "base_estimator": estimator})
    loaded = serialization._reconstruct_params(stored)
    assert loaded == {"B": [2, 4], "base_estimator": None}
    assert "could not be introspected" in caplog.text


def test_model_complexity_handles_unavailable_instance_counts(monkeypatch):
    from hugiml import compute_complexity

    model = SimpleNamespace(coef_=np.array([[0.4, 0.0]]))
    X = [[1, 2], [2, 3]]
    for malformed in ([-1, 4], [4]):
        monkeypatch.setattr(
            compute_complexity, "_linear_instance_inspection_units", lambda *args: malformed
        )
        assert compute_complexity.get_instance_inspection_units(model, X) is None
        assert (
            compute_complexity.get_complexity_report(model, X=X)["instance_inspection_units"][
                "available"
            ]
            is False
        )


def test_legacy_numeric_scaling_uses_stored_series_medians(fitted_classifier, monkeypatch):
    _, frame, y = fitted_classifier
    X = frame[["amount", "noise"]].to_numpy(dtype=np.float32)
    model = HUGIMLClassifier(
        L=2,
        topK=9,
        n_jobs=1,
        augmented_pair_transforms=False,
        feature_mode="original_plus_patterns",
    ).fit(X, y)
    sample = X[:6].copy()
    sample[0, 1] = np.nan
    expected = model.predict_proba(sample)
    monkeypatch.delattr(model, "_original_numeric_medians_array_", raising=False)
    monkeypatch.setattr(model, "_original_selected_feature_names_downstream_", None)
    np.testing.assert_allclose(model.predict_proba(sample), expected, rtol=1e-6)


def test_legacy_hybrid_original_block_retains_missing_and_unknown_categories(
    fitted_classifier, monkeypatch
):
    _, X, y = fitted_classifier
    model = HUGIMLClassifier(
        L=2,
        topK=10,
        n_jobs=1,
        augmented_pair_transforms=False,
        feature_mode="original_plus_patterns",
    ).fit(X, y)
    test = X.iloc[:8].copy()
    test.loc[0, "segment"] = "unseen"
    test.loc[1, "segment"] = None
    expected = model.predict_proba(test)
    monkeypatch.setattr(model, "_original_selected_feature_names_downstream_", None)
    np.testing.assert_allclose(model.predict_proba(test), expected)


def test_rpte_early_stopping_reports_when_no_tree_can_be_monitored():
    from hugiml.rpte_bounded_lookahead_leafwise import LeafWiseBoundedLookaheadRPTEFeatureLR

    X = np.zeros((24, 2))
    y = np.tile([0, 1], 12)
    model = LeafWiseBoundedLookaheadRPTEFeatureLR(
        min_samples_leaf=20, n_estimators=2, early_stopping=True, enable_lookahead=False
    ).fit(X, y)
    assert not model.early_stopping_used_
    assert model.early_stopping_fallback_reason_ == "no_tree_stage_available_for_monitoring"
    proba = model.predict_proba(X)
    np.testing.assert_allclose(proba, np.broadcast_to(proba[0], proba.shape))
    np.testing.assert_allclose(proba.sum(axis=1), 1)


def test_adaptive_heatmap_requires_scores_after_fitting(fitted_classifier):
    _, X, y = fitted_classifier
    model = HUGIMLClassifier(L=1, topK=8, n_jobs=1, augmented_pair_transforms=False).fit(X, y)
    assert model.per_feature_b_
    model.ig_scores_ = {}
    with pytest.raises(RuntimeError, match="ig_scores_ is empty"):
        model.ig_heatmap()


def test_causal_dashboard_styles_ignore_unavailable_metrics_and_keep_labels():
    pytest.importorskip("dash")
    pytest.importorskip("dash_bootstrap_components")
    from hugiml.causal_dashboard import dash_app

    assert dash_app._rank_styles(pd.DataFrame(), {"AUC": "max"}) == []
    rows = pd.DataFrame({"Model": ['model "A"', "model B"], "AUC": [0.8, 0.7]})
    rendered = dash_app._rank_styles(rows, {"missing": "min", "AUC": "max"})
    assert len(rendered) == 2
    assert rendered[0]["fontWeight"] == "800"
    assert '\\"A\\"' in rendered[0]["if"]["filter_query"]
    assert dash_app._effect_interval_text(0.1, np.nan, 0.2) == "Unavailable"


def test_readonly_audit_metadata_uses_missing_value_for_bad_legacy_median(
    fitted_classifier, monkeypatch
):
    _, X, y = fitted_classifier
    model = HUGIMLClassifier(
        L=1,
        topK=8,
        n_jobs=1,
        augmented_pair_transforms=False,
        feature_mode="original_plus_patterns",
    ).fit(X, y)
    monkeypatch.setattr(model, "_original_numeric_medians_", {"amount": "unavailable"})
    assert np.isnan(
        model.get_original_feature_standardization()["amount"]["median_imputation_value"]
    )
    assert model._format_source_observed_medians(None) == "not available"
    assert (
        model._format_source_observed_medians({"amount": "missing", "noise": 0.2})
        == "amount=missing, noise=0.2"
    )


@pytest.mark.parametrize(
    ("section", "mode", "message"),
    [
        ("init", "unused", "Invalid execution_mode in clf_init"),
        ("fit", "production", "Inconsistent execution_mode"),
        ("fit only", "unused", "Invalid execution_mode in model file"),
    ],
)
def test_load_validates_persisted_execution_mode(
    fitted_classifier, tmp_path, monkeypatch, section, mode, message
):
    import json
    from zipfile import ZipFile

    from hugiml.exceptions import HUGIMLSerializationError

    model, _, _ = fitted_classifier
    monkeypatch.delenv("HUGIML_MODEL_HMAC_KEY", raising=False)
    monkeypatch.delenv("HUGIML_REQUIRE_MODEL_HMAC", raising=False)
    path = tmp_path / "model.hugiml"
    model.save_model(path)
    with ZipFile(path) as archive:
        entries = {name: archive.read(name) for name in archive.namelist()}
    init = json.loads(entries["clf_init.json"])
    fit = json.loads(entries["clf_fit.json"])
    if section == "init":
        init["execution_mode"] = mode
    else:
        fit["execution_mode"] = mode
        if section == "fit only":
            init.pop("execution_mode", None)
    entries["clf_init.json"] = json.dumps(init).encode()
    entries["clf_fit.json"] = json.dumps(fit).encode()
    with ZipFile(path, "w") as archive:
        for name, value in entries.items():
            archive.writestr(name, value)
    with pytest.raises(HUGIMLSerializationError, match=message):
        HUGIMLClassifier.load_model(path)


def test_model_save_provides_clear_error_for_missing_output_directory(fitted_classifier, tmp_path):
    from hugiml.exceptions import HUGIMLSerializationError

    model, _, _ = fitted_classifier
    with pytest.raises(HUGIMLSerializationError, match="Failed to write model"):
        model.save_model(tmp_path / "missing" / "model.hugiml")


def test_model_complexity_reports_for_estimator_without_coefficient_alignment(
    fitted_classifier, monkeypatch
):
    from hugiml.compute_complexity import get_complexity_report

    model, _, _ = fitted_classifier
    monkeypatch.setattr(model.model_.named_steps["clf"], "coef_", np.array([[0.0]]))
    report = get_complexity_report(model)
    assert report["model_units"]["value"] > 0


def test_strict_source_policy_preserves_distinct_original_terms():
    from hugiml._classifier_support import _select_lr_source_policy_mask

    names = ["orig:a", "orig:b", "orig:a_level", "pattern:a=low, b=high"]
    sources = [frozenset("a"), frozenset("b"), frozenset("a"), frozenset(("a", "b"))]
    mask, _ = _select_lr_source_policy_mask(names, sources, "main_effect")
    np.testing.assert_array_equal(mask, [True, True, True, True])


def test_complexity_reports_rpte_with_single_binary_head_using_no_active_coefficients(
    fitted_rpte, monkeypatch
):
    from hugiml.compute_complexity import get_complexity_report, get_instance_inspection_units

    model, X, _ = fitted_rpte
    head = model.model_.named_steps["clf"]
    monkeypatch.setattr(head.logistic_, "coef_", np.zeros_like(head.logistic_.coef_))
    report = get_complexity_report(model, X=X.iloc[:5])
    assert report["model_units"]["value"] == 0
    np.testing.assert_array_equal(get_instance_inspection_units(model, X.iloc[:5]), np.zeros(5))


def test_model_fit_metadata_describes_verbose_native_and_python_paths(fitted_classifier, caplog):
    import logging

    _, X, y = fitted_classifier
    with caplog.at_level(logging.INFO):
        fused = HUGIMLClassifier(
            L=1,
            topK=8,
            n_jobs=1,
            verbose=1,
            adaptive_binning=False,
            augmented_pair_transforms=False,
        ).fit(X, y)
        standard = HUGIMLClassifier(
            L=2, topK=8, n_jobs=1, verbose=1, augmented_pair_transforms=False
        ).fit(X, y)
    assert "fused L=1 path" in caplog.text
    assert "fit complete" in caplog.text
    assert "adaptive binning" in caplog.text
    assert fused.fit_metadata_.n_samples == standard.fit_metadata_.n_samples == len(X)


def test_pattern_matrix_shape_requires_retained_or_cached_dimensions(
    fitted_classifier, monkeypatch
):
    model, _, _ = fitted_classifier
    monkeypatch.delattr(model, "x_train_hup_")
    monkeypatch.delattr(model, "_training_pattern_matrix_shape_", raising=False)
    with pytest.raises(RuntimeError, match="Training pattern matrix shape"):
        model.get_transformed_shape()


def test_canonicalizer_keeps_a_single_constant_feature_for_fit(fitted_classifier, monkeypatch):
    from copy import deepcopy

    model, _, _ = fitted_classifier
    model = deepcopy(model)
    monkeypatch.setattr(
        model, "_get_downstream_feature_names", lambda: ["pattern:first", "pattern:second"]
    )
    matrix = np.ones((10, 2), dtype=np.float32)
    result = model._canonicalize_lr_downstream_fit(matrix)
    assert result.shape == (10, 1)
    assert model._downstream_lr_canonicalization_["removed_constant_columns"] == 1


def test_get_original_feature_medians_uses_legacy_hybrid_training_metadata(
    fitted_classifier, monkeypatch
):
    _, X, y = fitted_classifier
    model = HUGIMLClassifier(
        L=2,
        topK=9,
        n_jobs=1,
        augmented_pair_transforms=False,
        feature_mode="original_plus_patterns",
    ).fit(X[["amount", "noise"]], y)
    monkeypatch.setattr(model, "_original_selected_feature_names_downstream_", None)
    monkeypatch.delattr(model, "_original_numeric_medians_array_")
    sample = X[["amount", "noise"]].iloc[:5].copy()
    sample.iloc[0, 0] = np.inf
    actual = model.predict_proba(sample)
    sample.iloc[0, 0] = model._original_numeric_medians_["amount"]
    np.testing.assert_allclose(actual, model.predict_proba(sample))


@pytest.mark.parametrize("mode", ["accuracy", "f1", "f1_macro", "f1_weighted"])
def test_standard_tuning_scoring_uses_fitted_labels_for_prior_candidate(mode, fitted_classifier):
    from sklearn.metrics import accuracy_score, f1_score

    from hugiml._classifier_tuning import _hugiml_score_model_for_tune

    model, X, y = fitted_classifier
    actual = _hugiml_score_model_for_tune(model, X, y, mode)
    pred = model.predict(X)
    expected = (
        accuracy_score(y, pred)
        if mode == "accuracy"
        else f1_score(
            y, pred, average={"f1": "binary", "f1_macro": "macro", "f1_weighted": "weighted"}[mode]
        )
    )
    assert actual == pytest.approx(expected)


def test_complexity_generic_linear_wrapper_rejects_inconsistent_child_width():
    from hugiml.compute_complexity import get_complexity_report

    model = SimpleNamespace(
        estimators_=[
            SimpleNamespace(coef_=np.array([[0.1, 0.2]])),
            SimpleNamespace(coef_=np.array([[0.3]])),
        ]
    )
    assert get_complexity_report(model) is None


def test_unparseable_values_in_numeric_block_raise_conversion_error():
    model = HUGIMLClassifier()
    data = np.array([[1.0, "unknown"], [2.0, "2.5"]], dtype=object)
    with pytest.raises(ValueError, match="could not convert"):
        model._to_float_array(pd.DataFrame(data))


def test_pruning_rejects_bad_index_and_empty_feature_selection(fitted_classifier):
    from hugiml.pruning import PatternEditor

    model, _, _ = fitted_classifier
    with pytest.raises(TypeError):
        PatternEditor(model).remove(["0"])
    editor = PatternEditor(model)
    with pytest.warns(UserWarning, match="ignoring out-of-range indices"):
        editor.remove([len(model.patterns_)])
    assert len(editor.list_patterns()) == len(model.patterns_)


def test_rpte_rules_only_view_maps_each_retained_leaf(fitted_rpte):
    model, X, _ = fitted_rpte
    head = model.model_.named_steps["clf"]
    rows = head.rule_table(feature_names=head.hugiml_feature_names)
    assert rows
    leaves = head.fe_.transform_leaves(model.transform(X))
    assert leaves.shape[1] == head.n_leaf_features_
    assert all(row["conditions"] for row in rows)
    assert len(rows) == np.count_nonzero(head.leaf_coefficients())


@pytest.mark.parametrize("kind", ["unfitted", "unsupported_state", "missing_array"])
def test_rpte_serialization_reports_incomplete_structured_state(
    kind, fitted_rpte, monkeypatch, tmp_path
):
    from hugiml import serialization
    from hugiml.exceptions import HUGIMLSerializationError
    from hugiml.rpte_bounded_lookahead_leafwise import LeafWiseBoundedLookaheadRPTEFeatureLR

    model, _, _ = fitted_rpte
    path = tmp_path / "model.hugiml"
    if kind == "unfitted":
        with pytest.raises(HUGIMLSerializationError, match="RPTE estimator must be fitted"):
            serialization._serialize_estimator_into(
                LeafWiseBoundedLookaheadRPTEFeatureLR(), {}, "head__"
            )
    elif kind == "unsupported_state":
        monkeypatch.setattr(
            model.model_.named_steps["clf"], "extra_fitted_state_", object(), raising=False
        )
        with pytest.raises(HUGIMLSerializationError, match="unsupported object"):
            model.save_model(path)
    else:
        with pytest.raises(HUGIMLSerializationError, match="missing from estimator_arrays"):
            serialization._unpack_structured_state(
                {serialization._STATE_ARRAY_MARKER: "matrix"}, {}
            )


def test_optional_resampling_reports_missing_package(fitted_classifier, monkeypatch):
    import sys

    from hugiml.multiclass import make_imbalanced_pipeline

    model, _, _ = fitted_classifier
    monkeypatch.setitem(sys.modules, "imblearn", None)
    with pytest.raises(ImportError, match="requires imbalanced-learn"):
        make_imbalanced_pipeline(model, strategy="smote")
    with pytest.raises(ValueError, match="Unknown strategy"):
        make_imbalanced_pipeline(model, strategy="unknown")


def test_strict_topk_small_hybrid_model_does_not_drop_any_columns(fitted_classifier):
    _, X, y = fitted_classifier
    model = HUGIMLClassifier(
        L=1,
        B=4,
        topK=100,
        n_jobs=1,
        adaptive_binning=False,
        augmented_pair_transforms=False,
        topk_budget_strict=True,
        feature_mode="original_plus_patterns",
    ).fit(X, y)
    assert model._strict_topk_feature_mask_.all()
    assert model.transform(X).shape[1] == len(model.get_downstream_features())


def test_monitored_cv_default_produces_five_auditable_splits(fitted_classifier):
    _, X, y = fitted_classifier
    model = HUGIMLClassifier(L=1, topK=9, n_jobs=1, augmented_pair_transforms=False)
    result = model.cross_validate_monitored(X, y)
    assert len(result["test_scores"]) == 5
    assert len(result["fold_drift"]) == 5
    assert len(result["fold_monitors"]) == 5


def test_save_rejects_rpte_members_without_fitted_logistic(fitted_rpte, monkeypatch, tmp_path):
    from hugiml.exceptions import HUGIMLSerializationError

    model, _, _ = fitted_rpte
    monkeypatch.delattr(model.model_.named_steps["clf"], "logistic_")
    with pytest.raises(HUGIMLSerializationError, match="RPTE estimator must be fitted"):
        model.save_model(tmp_path / "unfitted.hugiml")


def test_predict_requires_patterns_and_pruning_refit(fitted_classifier, monkeypatch):
    from hugiml.exceptions import HUGIMLPredictionError

    model, X, _ = fitted_classifier
    with monkeypatch.context() as scoped:
        scoped.delattr(model, "patterns_")
        with pytest.raises(HUGIMLPredictionError, match="Pattern state missing"):
            model.predict_proba(X)
    monkeypatch.setattr(model, "_pruning_requires_refit_", True, raising=False)
    with pytest.raises(RuntimeError, match="Refit the downstream model"):
        model.predict(X)


def test_model_loading_validates_missing_file_magic_and_expected_type(fitted_classifier, tmp_path):
    from hugiml.exceptions import HUGIMLSerializationError
    from hugiml.serialization import load_model

    model, _, _ = fitted_classifier
    with pytest.raises(HUGIMLSerializationError, match="Failed to open model file"):
        load_model(tmp_path / "missing")
    path = tmp_path / "model.hugiml"
    path.write_text("not a model", encoding="utf-8")
    with pytest.raises(HUGIMLSerializationError, match="not a recognised"):
        load_model(path)
    model.save_model(path)
    with pytest.raises(HUGIMLSerializationError, match="expected str"):
        load_model(path, expected_type=str)


def test_augmented_pair_metadata_can_describe_unavailable_coverage():
    model = HUGIMLClassifier()
    result = model._augmented_pair_effect_text(
        raw_formula="a+b",
        operation="sum",
        coefficient_raw_scale=np.nan,
        standardization_mean=0.5,
        standardization_scale=0.3,
        source_observed_medians={},
        pair_missing_policy="reference",
        eligible_rate=np.nan,
        missing_pair_rate=np.nan,
    )
    assert result["decision_direction"] == "effect_not_available"
    assert "both source values were observed" in result["raw_scale_note"]


def test_legacy_linear_adapter_validates_explicit_labels_with_no_shape_change():
    from hugiml.compute_complexity import get_instance_inspection_units

    not_fitted = SimpleNamespace(named_steps={"est": SimpleNamespace(coef_=np.array([[0.5, 0.0]]))})
    assert get_instance_inspection_units(not_fitted, [[0, 1]]) is None


def test_tuning_fingerprint_is_stable_for_unsorted_sparse_input():
    from scipy import sparse

    from hugiml._classifier_tuning import _hugiml_matrices_equal, _hugiml_matrix_fingerprint

    unsorted = sparse.csr_matrix(([1.0, 2.0], [1, 0], [0, 2]), shape=(1, 2))
    canonical = sparse.csr_matrix([[2.0, 1.0]])
    assert not unsorted.has_sorted_indices
    assert _hugiml_matrix_fingerprint(unsorted) == _hugiml_matrix_fingerprint(canonical)
    assert _hugiml_matrices_equal(canonical, unsorted)
    assert not unsorted.has_sorted_indices


def test_multiclass_report_rejects_unfitted_and_binary_models(fitted_classifier):
    from hugiml.multiclass import MulticlassHUGReport

    model, _, _ = fitted_classifier
    with pytest.raises((ValueError, RuntimeError), match="[Cc]lass|fitted|multiclass"):
        MulticlassHUGReport(HUGIMLClassifier())
    with pytest.raises((ValueError, RuntimeError), match="[Cc]lass|fitted|multiclass"):
        MulticlassHUGReport(model)


def test_predicted_group_comparison_can_handle_opaque_feature_labels(
    fitted_classifier, monkeypatch
):
    model, X, _ = fitted_classifier
    monkeypatch.setattr(model, "_training_numeric_dtypes_", [True] * X.shape[1])
    sample = X.iloc[:3].assign(segment=1)
    assert model.predict_proba(sample).shape == (3, 2)


@pytest.mark.parametrize("setting", [True, False])
def test_noop_metrics_context_preserves_execution(setting, monkeypatch):
    from hugiml import telemetry

    monkeypatch.setattr(telemetry, "_OTEL_ENABLED", setting)
    monkeypatch.setattr(telemetry.HUGIMLTracer, "_tracer", None)
    monkeypatch.setattr(telemetry.HUGIMLTracer, "_get_tracer", lambda: None)
    with telemetry.HUGIMLTracer.span("predict") as span:
        span.set_attribute("rows", 10)
        span.record_exception(ValueError("unused"))
    timer = telemetry._NoopHistogram()
    with timer.time():
        timer.observe(0.1)


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"leaf_config": "unsupported"}, "Unknown leaf_config"),
        ({"lookahead_child_mode": "unsupported"}, "lookahead_child_mode must be"),
    ],
)
def test_rpte_extractor_validates_tree_growth_configuration(options, message):
    from hugiml.rpte_bounded_lookahead_leafwise import LeafWiseBoundedLookaheadRPTEFeatureExtractor

    with pytest.raises(ValueError, match=message):
        LeafWiseBoundedLookaheadRPTEFeatureExtractor(**options)


def test_legacy_ebm_infers_arity_when_adapter_metadata_is_not_sequence():
    from hugiml.compute_complexity import get_complexity_report

    model = SimpleNamespace(term_scores_=[np.zeros((2, 2))], term_features_=0)
    assert get_complexity_report(model)["model_inspection_units"]["term_arities"] == [2]
    model.term_features_ = [SimpleNamespace()]
    assert get_complexity_report(model)["model_inspection_units"]["term_arities"] == [1]


def test_pattern_metadata_reports_zero_support_without_training_rows(
    fitted_classifier, monkeypatch
):
    from scipy import sparse

    model, _, _ = fitted_classifier
    monkeypatch.setattr(model, "x_train_hup_", sparse.csr_matrix((0, len(model.patterns_))))
    assert model._pattern_support_lookup() == {}


def test_legacy_numeric_binning_accepts_categorical_values_when_mask_is_short():
    model = HUGIMLClassifier()
    X = pd.DataFrame({"cat": ["blue", "red"], "numeric": [1.0, 2.0]})
    numeric, categorical = model._to_float_array(X, np.array([True, False]))
    np.testing.assert_array_equal(numeric[:, 1], [1.0, 2.0])
    assert categorical[0].tolist() == ["blue", "red"]
    assert categorical[1] is None


def test_standard_tune_rejects_unsupported_scoring_method(fitted_classifier):
    from hugiml._classifier_tuning import _hugiml_score_model_for_tune
    from hugiml.exceptions import HUGIMLParamError

    model, X, y = fitted_classifier
    with pytest.raises(HUGIMLParamError, match="Unsupported scoring value"):
        _hugiml_score_model_for_tune(model, X, y, "invalid")


def test_augmented_effect_summary_reports_a_zero_raw_coefficient():
    model = HUGIMLClassifier()
    result = model._augmented_pair_effect_text(
        raw_formula="a+b",
        operation="sum",
        coefficient_raw_scale=0.0,
        standardization_mean=0.5,
        standardization_scale=0.3,
        source_observed_medians={},
        pair_missing_policy="reference",
        eligible_rate=0.8,
        missing_pair_rate=0.2,
    )
    assert result["decision_direction"] == "raw_value_has_zero_linear_effect"
    assert result["risk_increases_when"] == "not_applicable"


def test_fixed_bin_range_monitoring_can_warn_about_drift(fitted_classifier):
    from hugiml.exceptions import HUGIMLRangeWarning

    model, X, _ = fitted_classifier
    test = X.iloc[:4].assign(amount=1000.0)
    with pytest.warns(HUGIMLRangeWarning, match="amount.*outside training range"):
        assert model.predict_proba(test).shape == (4, 2)


def test_missing_plot_dependency_explains_install_options(monkeypatch):
    import sys

    monkeypatch.setitem(sys.modules, "matplotlib", None)
    with pytest.raises(ImportError, match="hugiml-core"):
        HUGIMLClassifier._require_mpl()


def test_hug_fit_stops_before_mining_a_single_class(fitted_classifier):
    from hugiml.exceptions import HUGIMLValidationError

    _, X, y = fitted_classifier
    with pytest.raises(HUGIMLValidationError, match="At least 2 are required"):
        HUGIMLClassifier(n_jobs=1).fit(X, np.zeros_like(y))


def test_production_prior_roundtrip_preserves_labels_without_audit_matrix(
    fitted_classifier, monkeypatch, tmp_path
):
    from unittest.mock import Mock

    from hugiml import _classifier_training

    _, X, y = fitted_classifier
    monkeypatch.setattr(_classifier_training._core, "mine_patterns", Mock(return_value=[]))
    model = HUGIMLClassifier(
        L=2, topK=10, n_jobs=1, execution_mode="production", augmented_pair_transforms=False
    ).fit(X, y)
    path = tmp_path / "prior.hugiml"
    model.save_model(path)
    saved = HUGIMLClassifier.load_model(path)
    assert saved.execution_mode == "production"
    assert saved.fallback_strategy_ == "constant_prior"
    assert saved.get_transformed_shape() == (len(X), 0)
    np.testing.assert_allclose(saved.predict_proba(X), model.predict_proba(X))
    assert not hasattr(saved, "x_train_hup_")


def test_prediction_input_rejects_sparse_and_single_dimension(fitted_classifier):
    from scipy import sparse

    model, _, _ = fitted_classifier
    with pytest.raises(ValueError, match="does not support sparse input"):
        model._validate_test_input(sparse.csr_matrix(np.ones((3, 3))))
    with pytest.raises(ValueError, match="got 1D array"):
        model._validate_test_input(np.array([0.0, 1.0, 2.0]))


def test_ebm_reports_global_units_with_incompatible_instance_term_width():
    from hugiml.compute_complexity import get_complexity_report

    X = [[0], [1]]
    estimator = SimpleNamespace(
        term_scores_=[np.array([0.0, 0.2])], eval_terms=lambda X: np.zeros((2, 2))
    )
    report = get_complexity_report(estimator, X=X)
    assert report["model_units"]["value"] == 1
    assert report["instance_inspection_units"]["available"] is False


def test_rpte_legacy_provenance_keeps_original_source_order_for_iterable_atoms(fitted_rpte):
    from hugiml.rpte_bounded_lookahead_leafwise import LeafWiseBoundedLookaheadRPTEFeatureExtractor

    model, _, _ = fitted_rpte
    source = model.model_.named_steps["clf"].fe_
    instance = LeafWiseBoundedLookaheadRPTEFeatureExtractor(enable_lookahead=False)
    names = ["orig:a", "orig:b", "pattern:a=x, b=y"]
    instance.set_hugiml_feature_metadata(names, [], {"pattern:a=x, b=y": ("a", "b")})
    metadata = instance._metadata(3)
    assert metadata[0] == names
    assert metadata[3][2] == frozenset({"a", "b"})
    assert source.leaf_raw_owner_sets()


def test_mining_native_memory_error_preserves_cause_for_strict_policy(monkeypatch):
    from unittest.mock import Mock

    from hugiml import _classifier_training
    from hugiml.exceptions import HUGIMLMemoryError

    model = HUGIMLClassifier(L=2, mining_degradation_policy="raise")
    model.td_ = object()
    failure = MemoryError("memory exhausted")
    mine = Mock(side_effect=failure)
    monkeypatch.setattr(_classifier_training._core, "mine_patterns", mine)
    with pytest.raises(HUGIMLMemoryError, match="memory pressure") as exc:
        model._mine_with_fallback(np.array([0, 1]), 2, 8, deadline=None)
    assert exc.value.__cause__ is failure
    assert model.mining_audit_log_[0]["status"] == "memory_error"
    mine.assert_called_once()


def test_native_prediction_range_check_is_warning_only_for_unusual_object_values(fitted_classifier):
    model, X, _ = fitted_classifier
    unusual = X.iloc[:3].copy()
    unusual["amount"] = "not numeric"
    model._validate_test_input(unusual)


def test_legacy_estimator_constructor_failure_does_not_discard_other_parameters(caplog):
    from hugiml import serialization

    saved = {
        "base_estimator": {
            serialization._ESTIMATOR_PARAM_MARKER: True,
            "class": "sklearn.linear_model._logistic.LogisticRegression",
            "params": {"old_parameter": True},
        },
        "L": 2,
    }
    assert serialization._reconstruct_params(saved) == {"base_estimator": None, "L": 2}
    assert "Failed to reconstruct" in caplog.text


def test_monitoring_ignores_optional_missing_tracer_backend(monkeypatch):
    from hugiml import telemetry

    monkeypatch.setattr(telemetry, "_OTEL_ENABLED", False)
    monkeypatch.setattr(telemetry.HUGIMLTracer, "_tracer", None)
    assert telemetry.HUGIMLTracer._get_tracer() is None
    with telemetry._NoopSpan() as span:
        span.set_attribute("sample", 3)


def test_unavailable_downstream_feature_names_are_never_guessed(fitted_classifier, monkeypatch):
    model, _, _ = fitted_classifier
    monkeypatch.setattr(model, "_original_numeric_cols_", ["amount"], raising=False)
    monkeypatch.setattr(model, "_original_cat_cols_", [], raising=False)
    monkeypatch.setattr(model, "_original_dummy_columns_", [], raising=False)
    monkeypatch.setattr(model, "_original_scaler_", SimpleNamespace(), raising=False)
    with pytest.raises(HUGIMLSchemaError, match="unavailable during transform"):
        model._prepare_selected_original_features_for_downstream_transform(
            pd.DataFrame({"amount": [0]}),
            ["orig:amount", "orig:missing"],
        )


def test_shap_numeric_input_requires_feature_dimension():
    from hugiml.explainability import aggregate_shap_to_features

    with pytest.raises(ValueError, match="shape"):
        aggregate_shap_to_features(np.zeros(3), None)


@pytest.mark.parametrize(
    ("enabled", "active", "expected_snapshots"),
    [(True, False, 0), (False, True, 0), (True, True, 2)],
)
def test_memory_tracker_samples_only_an_active_trace(monkeypatch, enabled, active, expected_snapshots):
    from hugiml import _classifier_support as support

    snapshots = []

    def unexpected_tracing_change():
        pytest.fail("Fit changed the process-wide allocation tracer")

    def snapshot():
        snapshots.append(None)
        return SimpleNamespace(compare_to=lambda *_: [SimpleNamespace(size=1_000_000)])

    monkeypatch.setattr(support.tracemalloc, "is_tracing", lambda: active)
    monkeypatch.setattr(support.tracemalloc, "start", unexpected_tracing_change)
    monkeypatch.setattr(support.tracemalloc, "stop", unexpected_tracing_change)
    monkeypatch.setattr(support.tracemalloc, "take_snapshot", snapshot)
    monkeypatch.setattr(support, "_get_peak_rss_kb", lambda: 100)
    with support._MemoryTracker(enable_tracing=enabled) as tracker:
        with support._MemoryTracker(enable_tracing=enabled) as concurrent:
            pass
    assert len(snapshots) == expected_snapshots
    assert tracker.traced_peak_mb == (1.0 if expected_snapshots else 0.0)
    assert concurrent.traced_peak_mb == 0.0
    assert tracker.rss_mb == 0.0

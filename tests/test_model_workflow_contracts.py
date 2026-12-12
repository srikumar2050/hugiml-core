import json
import os
import subprocess
import sys
import textwrap
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import make_classification
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.multiclass import OneVsRestClassifier

from hugiml import HUGIMLClassifier
from hugiml.causal_evaluation import comparison_frame
from hugiml.compute_complexity import get_complexity_report
from hugiml.exceptions import HUGIMLSerializationError, HUGIMLValidationError, HUGIMLWarning
from hugiml.metrics import top_k_cumulative_contribution
from hugiml.pruning import PatternEditor
from hugiml.rpte_bounded_lookahead_leafwise import LeafWiseBoundedLookaheadRPTEFeatureLR
from hugiml.serialization import load_model, save_model


@pytest.fixture(scope="module")
def fitted():
    X, y = make_classification(n_samples=250, n_features=8, random_state=42)
    X = pd.DataFrame(X, columns=[f"x{i}" for i in range(X.shape[1])])
    return HUGIMLClassifier(B=5, L=1, topK=20, n_jobs=1).fit(X, y), X, y


def test_pattern_removal_invalidates_working_fit_and_reuses_vocabulary(fitted, tmp_path):
    model, X, y = fitted
    editor = PatternEditor(model).refit(X, y)
    old_patterns = model.get_hug_features()
    expected = model.predict_proba(X)
    editor.remove([0])
    assert editor.list_patterns()["coefficient"].isna().all()
    edited = editor._working_clf
    for operation in (
        lambda: edited.predict_proba(X),
        edited.feature_importances,
        editor.finalize,
        lambda: editor.calibrate(X, y),
    ):
        with pytest.raises(RuntimeError, match="(?i)refit"):
            operation()
    with pytest.raises(HUGIMLSerializationError, match="Refit"):
        save_model(edited, tmp_path / "pending.hugiml")
    reversed_X = X.iloc[::-1]
    revised = editor.refit(reversed_X, y[::-1]).finalize()
    assert revised.get_hug_features() == old_patterns[1:]
    assert revised.fit_metadata_.n_patterns == len(old_patterns) - 1
    path = tmp_path / "pruned.hugiml"
    save_model(revised, path)
    restored = load_model(path)
    assert restored.fit_metadata_.n_patterns == len(old_patterns) - 1
    np.testing.assert_allclose(restored.predict_proba(X), revised.predict_proba(X))
    np.testing.assert_array_equal(
        revised.x_train_hup_.toarray(), revised.transform_patterns(reversed_X).toarray()
    )
    np.testing.assert_allclose(model.predict_proba(X), expected)


def test_signed_model_requires_key(fitted, tmp_path, monkeypatch):
    model, X, _ = fitted
    signed = tmp_path / "signed.hugiml"
    monkeypatch.delenv("HUGIML_REQUIRE_MODEL_HMAC", raising=False)
    monkeypatch.setenv("HUGIML_MODEL_HMAC_KEY", "ab" * 32)
    save_model(model, signed)
    monkeypatch.delenv("HUGIML_MODEL_HMAC_KEY")
    with pytest.raises(HUGIMLSerializationError, match="signed.*HUGIML_MODEL_HMAC_KEY"):
        load_model(signed)
    monkeypatch.setenv("HUGIML_MODEL_HMAC_KEY", "ab" * 32)
    np.testing.assert_allclose(load_model(signed).predict_proba(X), model.predict_proba(X))


def test_sklearn_boosting_excludes_inactive_paths(fitted):
    _, X, y = fitted
    data = X.to_numpy()
    for cls in (GradientBoostingClassifier, RandomForestClassifier):
        model = cls(n_estimators=3, max_depth=2, random_state=42).fit(data, y)
        before = get_complexity_report(model, X=data)
        for estimator in np.asarray(model.estimators_).flat:
            estimator.tree_.value[:] = 0
        after = get_complexity_report(model, X=data)
        for key in ("model_units", "model_inspection_units", "instance_inspection_units"):
            score = "mean" if key == "instance_inspection_units" else "value"
            assert before[key][score] > 0
            assert after[key][score] == (
                0 if cls is GradientBoostingClassifier else before[key][score]
            )


def test_boosting_activity_uses_effective_contribution_and_shared_threshold(fitted):
    _, X, y = fitted
    data = X.to_numpy()
    model = GradientBoostingClassifier(
        n_estimators=1, max_depth=1, learning_rate=0.5, random_state=42
    ).fit(data, y)
    tree = model.estimators_[0, 0].tree_
    leaves = np.flatnonzero(tree.children_left == -1)
    tree.value[leaves[0]] = -2e-12  # Effective contribution equals the cutoff.
    tree.value[leaves[1]] = np.nextafter(2e-12, np.inf)
    default = get_complexity_report(model, X=data)
    assert default["model_units"]["value"] == 1
    assert default["model_inspection_units"]["value"] == 1
    assert 0 < default["instance_inspection_units"]["mean"] < 1
    custom = get_complexity_report(model, X=data, coefficient_tolerance=2e-12)
    assert custom["model_units"]["value"] == 0
    assert custom["instance_inspection_units"]["mean"] == 0


def test_causal_comparison_uses_holdout_for_all_effect_summaries():
    result = SimpleNamespace(
        tau=np.array([0.5, 0.6, 0.1, 0.3]),
        p0=np.array([0.0, 0.0, 0.1, 0.2]),
        p1=np.array([0.5, 0.6, 0.2, 0.5]),
        test_metrics={},
        fit_seconds=0.0,
    )
    analysis = {"test_idx": [2, 3], "results": {"treatment model": result}}
    row = comparison_frame(analysis, result.tau).iloc[0]
    assert row["ATE"] == pytest.approx(0.2)
    assert row["Mean P(Y|do(T=0))"] == pytest.approx(0.15)
    assert row["Mean P(Y|do(T=1))"] == pytest.approx(0.35)
    assert row["CATE SD"] == pytest.approx(0.1)
    assert row["Oracle CATE RMSE"] == 0


def test_auc_reports_class_missing_before_fitting(monkeypatch):
    y = np.repeat([0, 1, 2], [198, 100, 2])
    X = np.arange(len(y)).reshape(-1, 1)
    val = np.r_[0:40, 198:218]
    train = np.setdiff1d(np.arange(len(y)), val)

    def unexpected_fit(*args, **kwargs):
        pytest.fail("ROC AUC validation should run before any candidate fit")

    monkeypatch.setattr(HUGIMLClassifier, "fit", unexpected_fit)
    grid = {"L": [1], "topK": [10]}
    with pytest.raises(
        HUGIMLValidationError, match=r"Fold 1 validation.*missing validation classes=\[2\]"
    ):
        HUGIMLClassifier.tune(X, y, cv_splits=[(train, val)], param_grid=grid)
    with pytest.raises(HUGIMLValidationError, match=r"ROC AUC.*missing validation classes=\[2\]"):
        HUGIMLClassifier.fast_grid_tune(X[train], y[train], X[val], y[val], param_grid=grid)


def test_default_auc_tuning_reduces_integer_cv_for_rare_class():
    rng = np.random.default_rng(44)
    y = np.repeat([0, 1, 2], [198, 100, 2])
    X = pd.DataFrame(rng.normal(size=(len(y), 4)) + y[:, None], columns=list("abcd"))
    with pytest.warns(HUGIMLWarning, match="Reducing cv from 5 to 2"):
        result = HUGIMLClassifier.tune(
            X,
            y,
            param_grid={"L": [1], "topK": [12]},
            base_params={"n_jobs": 1},
            refit=False,
        )
    assert result.n_splits_ == 2
    assert np.isfinite(result.best_score_)


def test_concentration_excludes_nonpatterns_and_reports_unavailable():
    mixed = pd.DataFrame(
        {
            "feature_type": ["pattern", "pattern", "original", "augmented_pair"],
            "abs_coefficient": [3.0, 2.0, 10.0, 8.0],
        }
    )
    model = SimpleNamespace(patterns_=[], feature_importances=lambda: mixed)
    assert top_k_cumulative_contribution(model, [1, 2]) == {1: 0.6, 2: 1.0}
    with pytest.warns(RuntimeWarning, match="unavailable"):
        assert np.isnan(top_k_cumulative_contribution(SimpleNamespace(patterns_=[]), [1])[1])


def test_adaptive_fallback_keeps_seeded_stratified_sampling(monkeypatch):
    rng = np.random.default_rng(13)
    X = pd.DataFrame(rng.normal(size=(270, 2)), columns=["a", "b"])
    y = np.repeat([0, 1, 2], [200, 65, 5])
    from hugiml import _classifier_binning

    calls = []
    original = _classifier_binning._adap_select_b

    def record(values, labels, *args):
        calls.append(np.bincount(labels).tolist())
        return original(values, labels, *args)

    def failed_native(*args):
        raise RuntimeError("forced native fallback")

    monkeypatch.setattr(_classifier_binning, "_adap_select_b", record)
    monkeypatch.setattr(HUGIMLClassifier, "_apply_adaptive_binning_cpp_impl", failed_native)
    outcomes = []
    for seed in [1, 1, 2]:
        model = HUGIMLClassifier(
            adaptive_binning=True,
            adaptive_binning_sample_frac=0.2,
            adaptive_binning_sample_random_state=seed,
            n_jobs=1,
        )
        model.cat_cols_mask_ = [False, False]
        model.is_int_mask_ = [False, False]
        transformed = model._apply_adaptive_binning_cpp(X, y)
        assert len(transformed) == len(X)
        outcomes.append({k: tuple(v) for k, v in model._bin_edges_.items()})
    assert calls == [[40, 13, 1]] * 6
    assert outcomes[0] == outcomes[1]
    assert outcomes[0] != outcomes[2]


def test_pair_aware_native_and_fallback_use_same_sample(monkeypatch):
    from hugiml import _classifier_binning

    X = pd.DataFrame(np.arange(200, dtype=float).reshape(100, 2), columns=["a", "b"])
    y = np.repeat([0, 1], [70, 30])
    model = HUGIMLClassifier(
        adaptive_binning=True,
        adaptive_binning_sample_frac=0.4,
        n_jobs=1,
    )
    model.cat_cols_mask_ = [False, False]
    model.is_int_mask_ = [False, False]
    monkeypatch.setattr(
        model, "_select_interaction_relaxed_survivors_from_frame", lambda *args: ([], None)
    )
    native_rows = []
    python_rows = []
    select = _classifier_binning._adap_select_b

    def fail_native(data, labels, *args):
        native_rows.append((data.copy(), labels.copy()))
        raise RuntimeError("forced pair-aware fallback")

    def record(values, labels, *args):
        python_rows.append((values.copy(), labels.copy()))
        return select(values, labels, *args)

    monkeypatch.setattr(_classifier_binning._core, "select_pair_aware_adaptive_bins", fail_native)
    monkeypatch.setattr(_classifier_binning, "_adap_select_b", record)
    result = model._apply_pair_aware_adaptive_binning(X, y)
    assert len(result) == len(X)
    data, labels = native_rows[0]
    assert np.bincount(labels).tolist() == [28, 12]
    for i, (values, python_labels) in enumerate(python_rows):
        np.testing.assert_array_equal(values, data[:, i])
        np.testing.assert_array_equal(python_labels, labels)
    assert len(python_rows) == X.shape[1]


def test_rpte_pair_search_order_is_independent_of_openmp_threads():
    probe = textwrap.dedent("""
        import hashlib
        import json
        import numpy as np
        from hugiml._classifier_runtime import _core
        rng = np.random.default_rng(44)
        X = rng.integers(0, 2, size=(320, 20)).astype(float)
        X[:, 1:8] = X[:, [0]]
        y = (X[:, 0] != X[:, 19]).astype("int8")
        signatures = []
        for _ in range(10):
            result = _core.rpte_raw_pair_root_search(
                X, y, np.arange(18, dtype="int32"), np.full(18, .5),
                np.ones(18, dtype="uint8"), X[:, 18:].astype("uint8"), [0], 5, 3, 0,
            )
            assert len(result["a_idx"]) > 1
            fields = ("a_idx", "b_idx", "op", "threshold", "grow_gain")
            signatures.append(hashlib.sha256(b"".join(result[k].tobytes() for k in fields)).hexdigest())
        print(json.dumps(signatures))
    """)
    signatures = set()
    for threads in ("1", "2"):
        output = subprocess.check_output(
            [sys.executable, "-c", probe],
            env={**os.environ, "OMP_NUM_THREADS": threads},
            text=True,
        )
        signatures.update(json.loads(output))
    assert len(signatures) == 1


@pytest.mark.parametrize("wrapped", [False, True])
def test_rpte_direct_term_refit_preserves_leaf_matrix(fitted, wrapped, tmp_path):
    _, X, y = fitted
    estimator = LeafWiseBoundedLookaheadRPTEFeatureLR(
        n_estimators=2,
        depth=2,
        enable_lookahead=False,
        random_state=42,
    )
    if wrapped:
        estimator = OneVsRestClassifier(estimator, n_jobs=1)
    model = HUGIMLClassifier(
        B=5,
        L=1,
        topK=20,
        feature_mode="original_plus_patterns",
        base_estimator=estimator,
        n_jobs=1,
    ).fit(X, y)

    def head(clf):
        downstream = clf.model_.named_steps["clf"]
        return downstream.estimators_[0] if wrapped else downstream

    before = head(model)
    selected = int(before.direct_input_indices_[0])
    name = before.hugiml_feature_names[selected]
    editor = PatternEditor(model)
    output = editor.refit_rpte_direct_terms(X, y, [name], reason="test").finalize()
    after = head(output)
    assert output.get_hug_features() == model.get_hug_features()
    assert selected not in after.direct_input_indices_
    assert before.n_leaf_features_ > 0
    assert after.n_final_lr_features_ == before.n_final_lr_features_ - 1
    Z = before._as_csr(model.transform(X))
    assert (before.fe_.transform_leaves(Z) != after.fe_.transform_leaves(Z)).nnz == 0
    assert json.loads(editor.audit_report())["rpte_direct_term_removals"][0]["terms"] == [name]
    path = tmp_path / "edited.hugiml"
    save_model(output, path)
    np.testing.assert_allclose(
        load_model(path).predict_proba(X),
        output.predict_proba(X),
        rtol=2e-6,
        atol=1e-7,
    )


def test_model_save_failure_preserves_existing_artifact(fitted, tmp_path, monkeypatch):
    import zipfile

    model, X, _ = fitted
    path = tmp_path / "model.hugiml"
    save_model(model, path)
    before = path.read_bytes()
    with monkeypatch.context() as patch:
        def fail_write(*args, **kwargs):
            raise OSError("simulated write failure")

        patch.setattr(zipfile.ZipFile, "writestr", fail_write)
        with pytest.raises(HUGIMLSerializationError, match="simulated write failure"):
            save_model(model, path)
    assert path.read_bytes() == before
    assert list(tmp_path.iterdir()) == [path]
    np.testing.assert_allclose(load_model(path).predict_proba(X), model.predict_proba(X))


def test_pruning_refit_validates_labels_and_keeps_public_probability_order():
    values, y = make_classification(
        n_samples=300, n_features=6, n_informative=4,
        n_redundant=0, n_classes=3, random_state=17,
    )
    X = pd.DataFrame(values, columns=list("abcdef"))
    model = HUGIMLClassifier(L=1, topK=25, n_jobs=1).fit(X, y)
    editor = PatternEditor(model).remove([0])
    with pytest.raises(ValueError, match="original fitted classes"):
        editor.refit(X[y != 1], y[y != 1])
    with pytest.raises(HUGIMLValidationError, match="integer class labels"):
        editor.refit(X, y + 0.4)
    revised = editor.refit(X, y.astype(float)).finalize()
    np.testing.assert_array_equal(revised.classes_, revised.model_.classes_)
    expected = revised.predict_proba(X)
    revised.max_predict_ms = 100_000
    np.testing.assert_allclose(revised.predict_proba(X), expected)


def test_adaptive_preprocessing_consumes_prediction_budget(fitted, monkeypatch):
    from hugiml import _classifier_training

    _, X, y = fitted
    model = HUGIMLClassifier(L=1, topK=20, n_jobs=1, adaptive_binning=True).fit(X, y)
    assert model._bin_edges_
    model.max_predict_ms = 10
    clock = [0.0]
    batches = []
    prebin = model._prebin_for_predict

    def slow_prebin(chunk):
        batches.append(len(chunk))
        clock[0] += 0.05
        return prebin(chunk)

    monkeypatch.setattr(_classifier_training, "time", SimpleNamespace(perf_counter=lambda: clock[0]))
    monkeypatch.setattr(model, "_prebin_for_predict", slow_prebin)
    with pytest.warns(HUGIMLWarning, match="after 0/250 rows"):
        actual = model.predict_proba(X)
    np.testing.assert_allclose(actual, 0.5)
    assert batches == [100]


@pytest.mark.parametrize("method", ["sigmoid", "isotonic"])
def test_pruning_calibrates_frozen_model_and_rejects_unsupported_save(fitted, tmp_path, method):
    _, X, y = fitted
    original = HUGIMLClassifier(B=5, L=1, topK=20, n_jobs=1).fit(X.iloc[:170], y[:170])
    editor = PatternEditor(original).remove([0]).refit(X.iloc[:170], y[:170])
    X_cal, y_cal = X.iloc[170:], y[170:]
    inner = editor._working_clf.model_.named_steps["clf"]
    coefficients = inner.coef_.copy()

    with pytest.raises(HUGIMLValidationError, match="integer class labels"):
        editor.calibrate(X_cal, y_cal + 0.4, method=method)
    with pytest.raises(ValueError, match="original fitted classes"):
        editor.calibrate(X_cal[y_cal == 0], y_cal[y_cal == 0], method=method)

    revised = editor.calibrate(X_cal, y_cal, method=method).finalize()
    calibrator = revised.model_.named_steps["clf"]
    base = calibrator.calibrated_classifiers_[0].estimator
    np.testing.assert_array_equal(base.coef_, coefficients)
    np.testing.assert_array_equal(calibrator.classes_, original.classes_)
    np.testing.assert_allclose(revised.predict_proba(X_cal).sum(axis=1), 1.0)

    path = tmp_path / "model.hugiml"
    save_model(original, path)
    previous = path.read_bytes()
    with pytest.raises(HUGIMLSerializationError, match="Saving calibrated downstream"):
        save_model(revised, path)
    assert path.read_bytes() == previous


def test_production_pruning_retains_aggregate_matrix_metadata_only(fitted, tmp_path):
    _, X, y = fitted
    original = HUGIMLClassifier(
        B=5, L=1, topK=20, n_jobs=1, execution_mode="production",
        feature_mode="original_plus_patterns",
    ).fit(X, y)
    revised = PatternEditor(original).remove([0]).refit(X.iloc[:200], y[:200]).finalize()
    assert not hasattr(revised, "x_train_hup_")
    assert not hasattr(revised, "x_train_downstream_")
    assert revised.fit_metadata_.n_patterns == len(original.patterns_) - 1

    pattern_matrix = revised.transform_patterns(X.iloc[:200])
    downstream_matrix = revised.transform(X.iloc[:200])
    assert revised._training_pattern_matrix_shape_ == pattern_matrix.shape
    assert revised._training_pattern_matrix_nnz_ == pattern_matrix.nnz
    assert revised._training_downstream_matrix_shape_ == downstream_matrix.shape
    downstream_nnz = (
        downstream_matrix.nnz
        if hasattr(downstream_matrix, "nnz")
        else np.count_nonzero(downstream_matrix)
    )
    assert revised._training_downstream_matrix_nnz_ == downstream_nnz

    path = tmp_path / "production.hugiml"
    save_model(revised, path)
    restored = load_model(path)
    assert restored._training_pattern_matrix_shape_ == pattern_matrix.shape
    assert restored._training_downstream_matrix_shape_ == downstream_matrix.shape
    assert not hasattr(restored, "x_train_hup_")
    assert not hasattr(restored, "x_train_downstream_")
    np.testing.assert_allclose(restored.predict_proba(X), revised.predict_proba(X))


def test_patterns_only_rejects_removing_all_patterns_before_editing(fitted):
    model, X, y = fitted
    editor = PatternEditor(model)
    names = model.get_hug_features()
    with pytest.raises(ValueError, match="Keep at least one pattern"):
        editor.remove(list(range(len(names))))
    assert editor._working_clf.get_hug_features() == names
    assert not getattr(editor._working_clf, "_pruning_requires_refit_", False)
    revised = editor.remove([0]).refit(X, y).finalize()
    assert revised.get_hug_features() == names[1:]


def test_hybrid_pruning_can_retain_original_features_alone(fitted):
    _, X, y = fitted
    model = HUGIMLClassifier(
        L=1, topK=15, n_jobs=1, feature_mode="original_plus_patterns"
    ).fit(X, y)
    editor = PatternEditor(model)
    revised = editor.remove(list(range(len(model.patterns_)))).refit(X, y).finalize()
    assert revised.get_hug_features() == []
    assert all(name.startswith("orig:") for name in revised.get_downstream_features())
    assert revised.predict_proba(X).shape == (len(X), len(model.classes_))


def test_pattern_editor_rejects_unfitted_model():
    with pytest.raises(RuntimeError, match="must be fitted"):
        PatternEditor(HUGIMLClassifier())


def test_pattern_keyword_pruning_can_require_exact_case(fitted):
    original, _, _ = fitted
    labels = original.get_hug_features()
    keyword = labels[0]
    matching = [label for label in labels if keyword in label]

    editor = PatternEditor(original).remove_by_keyword(keyword, case_sensitive=True)

    assert editor.diff()["n_current"] == len(labels) - len(matching)
    assert original.get_hug_features() == labels

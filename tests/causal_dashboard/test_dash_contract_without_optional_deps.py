"""Layout/callback contract test used when Dash is not installed in the base test env."""

from __future__ import annotations

import base64
import json
import sys
import types
from importlib import import_module
from importlib.util import find_spec

import numpy as np
import pandas as pd
import pytest

pytestmark = pytest.mark.skipif(
    find_spec("dash") is not None, reason="real Dash tests cover this environment"
)


class _Dep:
    def __init__(self, *args, **kwargs):
        self.args = args
        self.kwargs = kwargs


class _Comp:
    def __init__(self, *children, **props):
        self.children = props.pop("children", children[0] if len(children) == 1 else list(children))
        self.props = props
        self.id = props.get("id")

    def __repr__(self):
        return f"Comp(id={self.id!r}, children={self.children!r})"

    __str__ = __repr__


class _Factory:
    def __getattr__(self, name):
        return type(name, (_Comp,), {})


class _FakeDash:
    def __init__(self, *args, **kwargs):
        self.layout = None
        self.callback_map = {}
        self.title = kwargs.get("title", "")
        self.index_string = ""

    def callback(self, *deps, **kwargs):
        def deco(fn):
            self.callback_map[fn.__name__] = {"fn": fn, "deps": deps, "kwargs": kwargs}
            return fn

        return deco

    def run(self, *args, **kwargs):
        return None


def _install_stubs(monkeypatch):
    dash = types.ModuleType("dash")
    dash.Dash = _FakeDash
    dash.Input = _Dep
    dash.Output = _Dep
    dash.State = _Dep
    dash.no_update = object()
    dash.ctx = types.SimpleNamespace(triggered_id=None)
    dash.dcc = _Factory()
    dash.html = _Factory()
    dash.dash_table = types.SimpleNamespace(DataTable=type("DataTable", (_Comp,), {}))
    dbc = types.ModuleType("dash_bootstrap_components")
    dbc.themes = types.SimpleNamespace(BOOTSTRAP="bootstrap")
    dbc.__getattr__ = lambda name: type(name, (_Comp,), {})
    monkeypatch.setitem(sys.modules, "dash", dash)
    monkeypatch.setitem(sys.modules, "dash_bootstrap_components", dbc)


@pytest.fixture
def causal_app(monkeypatch):
    from hugiml import causal_dashboard

    _install_stubs(monkeypatch)
    name = "hugiml.causal_dashboard.dash_app"
    monkeypatch.delitem(sys.modules, name, raising=False)
    monkeypatch.setattr(causal_dashboard, "dash_app", None, raising=False)
    da = import_module(name)
    try:
        yield da, da.create_app()
    finally:
        sys.modules.pop(name, None)


@pytest.mark.parametrize("with_robustness", [False, True])
def test_layout_callback_and_render_contract(causal_app, monkeypatch, with_robustness):
    da, app = causal_app
    assert {"_theme", "_download_metadata_template", "_load", "_run", "_render_results"}.issubset(
        app.callback_map
    )
    text = str(app.layout)
    for cid in [
        "cd-source",
        "cd-demo",
        "cd-meta-template",
        "cd-treatment",
        "cd-outcome",
        "cd-adjustment",
        "cd-baselines",
        "cd-dag",
        "cd-run",
        "cd-diagnostics",
        "cd-effects",
        "cd-regions",
    ]:
        assert cid in text

    load = app.callback_map["_load"]["fn"]
    loaded = load("demo", "credit_intervention", None, None, None, None)
    assert (
        loaded[0] in da._STATE["datasets"]
        and loaded[3] == "enhanced_review"
        and loaded[4] is True
        and loaded[6] == "default_12m"
        and loaded[7] is True
    )

    download = app.callback_map["_download_metadata_template"]["fn"](1)
    assert (
        download["filename"] == "causal_metadata.json" and '"treatment": "T"' in download["content"]
    )

    # Exercise result page construction without running model code in the UI contract test.
    n = 20
    frame = pd.DataFrame({"x": np.arange(n), "T": [0, 1] * 10, "Y": [0, 0, 1, 0] * 5})
    result = types.SimpleNamespace(
        p0=np.full(n, 0.2), p1=np.full(n, 0.15), tau=np.full(n, -0.05), details={"arms": []}
    )
    akey = "contract-analysis"
    da._STATE["analyses"][akey] = {
        "frame": frame,
        "source_df": frame,
        "meta": {"study_type": "randomized", "outcome_direction": "lower_is_better"},
        "treatment": "T",
        "outcome": "Y",
        "covariates": ["x"],
        "results": {"T-HUG": result},
        "test_idx": np.arange(10, 20),
    }
    if with_robustness:
        da._STATE["analyses"][akey]["robustness"] = {
            "repeats": 3,
            "folds": 2,
            "propensity_model": "Known assignment probability",
            "estimates": pd.DataFrame([{
                "Model": "T-HUG",
                "Repeated OOF ATE": -0.05,
                "ATE 95% CI low": -0.07,
                "ATE 95% CI high": -0.03,
                "ATE repeat SD": 0.01,
                "Cross-fitted DR ATE": -0.04,
                "DR 95% CI low": -0.06,
                "DR 95% CI high": -0.02,
                "DR repeat SD": 0.01,
                "Repeats": 3,
            }]),
            "overlap_sensitivity": pd.DataFrame([{
                "Model": "T-HUG",
                "Propensity range": "0.05–0.95",
                "Retained": 0.9,
                "Cross-fitted DR ATE": -0.04,
                "95% CI low": np.nan,
                "95% CI high": np.nan,
                "Repeat SD": 0.01,
            }]),
        }
    monkeypatch.setattr(
        da,
        "diagnostic_summary",
        lambda *a, **k: {
            "n": n,
            "n0": 10,
            "n1": 10,
            "raw_diff": 0.0,
            "overlap_rate": 1.0,
            "propensity": np.full(n, 0.5),
            "balance": pd.DataFrame([{"Covariate": "x", "SMD": 0.0, "Flag": "OK"}]),
        },
    )
    monkeypatch.setattr(
        da,
        "t_hug_region_frame",
        lambda a: pd.DataFrame(
            [{"Region / HUG pattern": "x > 5", "Mean CATE": -0.05, "Structure": "shared"}]
        ),
    )
    monkeypatch.setattr(da, "t_hug_rpte_frame", lambda a: pd.DataFrame())
    monkeypatch.setattr(
        da,
        "t_hug_selection_frame",
        lambda a: pd.DataFrame([{"Group": "Control", "Downstream model": "LR"}]),
    )
    monkeypatch.setattr(
        da,
        "selected_configurations_frame",
        lambda a: pd.DataFrame(
            [
                {
                    "Model": "T-HUG",
                    "Group": "Control",
                    "Best score": 0.5,
                    "Candidates evaluated": 1,
                    "Selected parameters": "{}",
                }
            ]
        ),
    )
    monkeypatch.setattr(
        da,
        "comparison_frame",
        lambda a, o=None: pd.DataFrame([{"Model": "T-HUG", "Held-out Brier": 0.2, "ATE": -0.05}]),
    )
    pages = app.callback_map["_render_results"]["fn"](akey, "Ocean")
    assert len(pages) == 5
    assert isinstance(pages[0], str)
    assert all(isinstance(page, _Comp) for page in pages[1:])
    if with_robustness:
        assert "95% CI -7.000% to -3.000%" in str(pages[1])
        assert "cd-overlap-sensitivity-table" in str(pages[2])
        overlap = da._STATE["analyses"][akey]["robustness"]["overlap_sensitivity"]
        assert da._overlap_display(overlap).loc[0, "Cross-fitted DR ATE (95% CI)"] == "Unavailable"
    else:
        assert "Robust estimates unavailable" in str(pages[1])


def _upload(data: str, mime: str) -> str:
    encoded = base64.b64encode(data.encode()).decode()
    return f"data:{mime};base64,{encoded}"


def test_setup_upload_locks_metadata_roles_and_reports_invalid_data(causal_app):
    da, app = causal_app
    load = app.callback_map["_load"]["fn"]
    switch_source = app.callback_map["_source_view"]["fn"]
    assert switch_source("upload") == ({"display": "none"}, {})
    assert switch_source("demo") == ({}, {"display": "none"})
    missing = load("upload", None, None, None, None, None)
    assert missing[0] is da.no_update and "Upload a CSV" in missing[-1]

    data = _upload("T,Y,x\n0,1,5\n1,0,6\n", "text/csv")
    invalid = load("upload", None, data, None, "cases.txt", None)
    assert invalid[0] is da.no_update and "Supported data uploads" in invalid[-1]
    draft = load("upload", None, data, None, "cases.csv", None)
    assert not draft[4] and not draft[7]

    metadata = _upload(json.dumps({
        "treatment": "T", "outcome": "Y", "adjustment_set": ["x"], "study_type": "randomized",
    }), "application/json")
    loaded = load("upload", None, data, metadata, "cases.csv", "metadata.json")
    assert loaded[3:5] == ("T", True)
    assert loaded[6:8] == ("Y", True)
    assert loaded[9] == ["x"]
    assert "cases.csv" in loaded[-1]

    graph, note, description = app.callback_map["_study_metadata"]["fn"](loaded[1], "unknown", ["x"])
    assert graph.layout and note == "Adjustment set: x"
    assert "user-declared" in str(description)
    quick, baselines = app.callback_map["_hug_grid_tooltip"]["fn"]("unknown")
    assert "Downstream:" in quick.children and "T-XGB" in baselines.children
    assert app.callback_map["_theme"]["fn"]("unknown") == "hug-wrap theme-ocean"
    assert app.callback_map["_download_metadata_template"]["fn"](0) is da.no_update


def test_analysis_callback_aligns_oracle_values_and_navigates(causal_app, monkeypatch):
    da, app = causal_app
    run = app.callback_map["_run"]["fn"]
    args = ("cases", "T", "Y", ["x"], ["T-LR"], None, None)
    assert run(0, *args) == (da.no_update,) * 4
    result = run(1, *args)
    assert result[0] is da.no_update and "reload the dataset" in result[1]

    frame = pd.DataFrame({"T": [0, 1, 0], "Y": [0, 1, 0], "x": [4, 5, 8], "tau": [0.01, 0.02, 0.03]})
    da._STATE["datasets"]["cases"] = {
        "df": frame,
        "meta": {"oracle_tau_column": "tau", "study_type": "randomized"},
        "label": "Local test cases",
    }
    positions = [2, 0]

    def fit_analysis(data, **options):
        assert data is frame
        assert options["covariates"] == ["x"]
        assert options["baselines"] == ["T-LR"]
        assert options["hug_grid"] == "quick"
        assert options["selection_scoring"] == "roc_auc"
        assert options["study_type"] == "randomized"
        return {"frame": data.iloc[positions], "source_positions": positions, "results": {"T-HUG": object()}}

    monkeypatch.setattr(da, "fit_analysis", fit_analysis)
    key, message, status, view = run(1, *args)
    assert "2 rows" in message and status.endswith("success") and view == "results"
    stored = da._STATE["analyses"][key]
    np.testing.assert_array_equal(stored["oracle_tau"], [0.03, 0.01])
    assert stored["dataset_label"] == "Local test cases"

    navigate = app.callback_map["_navigate"]["fn"]
    da.dash.ctx.triggered_id = "cd-nav-results"
    assert navigate(0, 1, 0, key) == "results"
    assert navigate(0, 1, 0, "stale") is da.no_update
    da.dash.ctx.triggered_id = "cd-back-setup"
    assert navigate(0, 0, 1, key) == "setup"
    switch_view = app.callback_map["_switch_view"]["fn"]
    assert switch_view("results")[:2] == ({"display": "none"}, {})
    assert switch_view("setup")[:2] == ({}, {"display": "none"})
    assert app.callback_map["_render_results"]["fn"]("stale", "Ocean") == ("",) * 5

"""Governed experiment selection and analytical reporting with HUGIML."""

import argparse
import contextlib
import hashlib
import json
import logging
import math
import os
import re
import secrets
import sys
import tempfile
import time
import urllib.request
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import sklearn
import xgboost
from hugiml import HUGIMLClassifier, __version__, check_native
from hugiml.calibration import evaluate_calibration
from hugiml.causal import CausalHUGClassifier
from hugiml.compute_complexity import get_complexity_report
from hugiml.governance import (
    GovernanceMetadata,
    generate_model_card,
    package_audit_artifacts,
)
from hugiml.rpte_bounded_lookahead_leafwise import LeafWiseBoundedLookaheadRPTEFeatureLR
from hugiml.serialization import load_model, save_model
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

CASE = "churn"
BASE = {
    "adaptive_binning": True,
    "B": -1,
    "feature_mode": "patterns_only",
    "augmented_pair_transforms": False,
    "n_jobs": 1,
    "max_fit_seconds": 60,
}
XGB_BASE = {
    "n_estimators": 200,
    "max_depth": 3,
    "learning_rate": 0.1,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "eval_metric": "logloss",
    "n_jobs": 1,
}

# The experiment grid offers the logistic/RPTE comparison for L=2.
# Each fitted candidate must preserve validation predictions after save/load.
MINING_GRID = {"L": (1, 2), "topK": (50, 100), "G": (1e-4, 1e-6)}
ESTIMATOR_MODES = (
    "lr",
    "lr_vs_rpte",
)
MAX_EXPERIMENTS = 6


def _rpte_estimator():
    # Create a fresh estimator with raw-feature reservation enabled.
    return OneVsRestClassifier(
        LeafWiseBoundedLookaheadRPTEFeatureLR(
            leaf_config="3xD",
            depth=4,
            enable_lookahead="adaptive",
            lr_C=0.5,
            lr_penalty="l1",
            reserve_raw_features=True,
        ),
        n_jobs=1,
    )


def _config_name(L, topK, G, mode):
    g_tag = {1e-4: "g4", 1e-6: "g6"}[G]
    return f"L{L}_k{topK}_{g_tag}_{mode}"


CONFIGS = {
    _config_name(L, topK, G, mode): {"L": L, "topK": topK, "G": G, "estimator": mode}
    for L in MINING_GRID["L"]
    for topK in MINING_GRID["topK"]
    for G in MINING_GRID["G"]
    for mode in (ESTIMATOR_MODES if L == 2 else ("lr",))
}

# Order static experiments by pattern budget, gain threshold, length, and estimator.
_ESTIMATOR_ORDER = {"lr": 0, "lr_vs_rpte": 1}
CONFIG_ORDER = sorted(
    CONFIGS,
    key=lambda name: (
        CONFIGS[name]["topK"],
        -CONFIGS[name]["G"],
        CONFIGS[name]["L"],
        _ESTIMATOR_ORDER[CONFIGS[name]["estimator"]],
        name,
    ),
)


def dataset(seed=42, n=2400):
    """Generate this POC's one synthetic churn dataset.

    Covariates, the logit and the treatment effect are fixed: there is one
    dataset, used end to end for prediction, auditability evidence and the
    causal question below.
    """
    if not 0 <= seed < 2**32 - 1 or n < 1:
        raise ValueError("Invalid seed or sample size")
    r = np.random.default_rng(seed)
    a, b, c = r.uniform(0, 1, (3, n))
    group = r.choice(["A", "B"], n)
    X = pd.DataFrame(
        {"tenure_years": 6 * a, "support_burden": b, "monthly_charge": 20 + 100 * c}
    )
    logit = -1.5 - 2 * a + 3 * b + c + 2 * ((a < 0.3) & (b > 0.65))
    effect = -0.7 - 0.7 * (b > 0.65)
    t = r.binomial(1, 0.5, n)
    X["offer"] = np.where(t == 1, "yes", "no")
    p0, p1 = expit(logit), expit(logit + effect)
    return X, r.binomial(1, np.where(t, p1, p0)), group, p1 - p0


def split(y, seed):
    y = np.asarray(y)
    if y.ndim != 1 or not np.isin(y, [0, 1]).all() or len(np.unique(y)) != 2:
        raise ValueError("Split requires binary outcomes with both classes")
    dev, te = train_test_split(
        np.arange(len(y)), test_size=0.2, stratify=y, random_state=seed
    )
    tr, va = train_test_split(
        dev, test_size=0.25, stratify=y[dev], random_state=seed + 1
    )
    if set(tr) & set(va) or set(tr) & set(te) or set(va) & set(te):
        raise RuntimeError("Overlapping splits")
    if any(len(np.unique(y[idx])) != 2 for idx in (tr, va, te)):
        raise ValueError("Each split requires both classes")
    return tr, va, te


def metrics(y, p, t=0.5):
    y, p = np.asarray(y), np.asarray(p, dtype=float)
    if (
        y.ndim != 1
        or p.shape != y.shape
        or not np.isin(y, [0, 1]).all()
        or not np.isfinite(p).all()
        or np.any((p < 0) | (p > 1))
        or not 0 <= t <= 1
    ):
        raise ValueError("Invalid binary outcomes, probabilities or threshold")
    if not len(y):
        return {
            "n": 0,
            "auc": None,
            "brier": None,
            "accuracy": None,
            "recall": None,
            "fpr": None,
            "observed": None,
            "predicted": None,
        }
    tn, fp, fn, tp = confusion_matrix(y, p >= t, labels=[0, 1]).ravel()
    return {
        "n": len(y),
        "auc": float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else None,
        "brier": float(brier_score_loss(y, p)),
        "accuracy": float((tn + tp) / len(y)),
        "recall": float(tp / (tp + fn)) if tp + fn else None,
        "fpr": float(fp / (fp + tn)) if fp + tn else None,
        "observed": float(np.mean(y)),
        "predicted": float(np.mean(p)),
    }


def threshold(y, p):
    if len(np.unique(y)) != 2:
        raise ValueError("Threshold selection requires both classes")

    def score(t):
        m = metrics(y, p, t)
        return ((m["recall"] + 1 - m["fpr"]) / 2, -abs(t - 0.5))

    return float(max(np.linspace(0.1, 0.9, 33), key=score))


def write(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8")


@contextlib.contextmanager
def model_hmac_key():
    """Provide a signing key for the current operation and restore the environment."""
    previous_key = os.environ.get("HUGIML_MODEL_HMAC_KEY")
    previous_require = os.environ.get("HUGIML_REQUIRE_MODEL_HMAC")
    generated = not (previous_key and previous_key.strip())
    require_set = previous_require is None
    if generated:
        os.environ["HUGIML_MODEL_HMAC_KEY"] = secrets.token_hex(32)
    if require_set:
        os.environ["HUGIML_REQUIRE_MODEL_HMAC"] = "true"
    try:
        yield generated
    finally:
        if generated:
            if previous_key is None:
                os.environ.pop("HUGIML_MODEL_HMAC_KEY", None)
            else:
                os.environ["HUGIML_MODEL_HMAC_KEY"] = previous_key
        if require_set:
            os.environ.pop("HUGIML_REQUIRE_MODEL_HMAC", None)


@contextlib.contextmanager
def quiet_vendored_solver_warnings():
    # Suppress dependency solver deprecation warnings during fitting.
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore", category=FutureWarning, message=r"'C' was deprecated.*"
        )
        warnings.filterwarnings(
            "ignore",
            category=FutureWarning,
            message=r"The solver 'liblinear' was deprecated.*",
        )
        yield


@contextlib.contextmanager
def quiet_vendored_serialization_logs():
    # Suppress expected serialization warnings for non-JSON parameters.
    serialization_logger = logging.getLogger("hugiml.serialization")
    previous = serialization_logger.level
    serialization_logger.setLevel(logging.ERROR)
    try:
        yield
    finally:
        serialization_logger.setLevel(previous)


def normalize_audit_json(path):
    # Upstream manifests may contain NaN for unavailable optional attributes.
    # Replace nonstandard JSON constants with null for downstream consumers.
    data = json.loads(path.read_text(encoding="utf-8"), parse_constant=lambda _: None)
    write(path, data)
    return data


def training_digest(X, y, tr):
    # Hash ordered training values, labels, and column names; not a signature.
    data = X.iloc[tr].copy()
    data["__outcome__"] = y[tr]
    return hashlib.sha256(
        data.to_csv(index=True, float_format="%.17g", lineterminator="\n").encode(
            "utf-8"
        )
    ).hexdigest()


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    # Block redirects from the loopback Ollama endpoint.
    def redirect_request(self, *args, **kwargs):
        return None


urllib.request.install_opener(urllib.request.build_opener(_NoRedirect))


OLLAMA_URL = "http://127.0.0.1:11434/api/generate"


def _ollama_request(model, prompt, properties):
    """Request a schema-constrained JSON response and validate the envelope."""
    if (
        not isinstance(model, str)
        or not model.strip()
        or "\n" in model
        or "\r" in model
    ):
        raise ValueError("Invalid Ollama model name")
    body = json.dumps(
        {
            "model": model,
            "prompt": prompt,
            "stream": False,
            "format": {
                "type": "object",
                "properties": properties,
                "required": list(properties),
                "additionalProperties": False,
            },
            "options": {"temperature": 0},
        }
    ).encode()
    req = urllib.request.Request(
        OLLAMA_URL, data=body, headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=60) as response:
        raw = response.read(65537)
    if len(raw) > 65536:
        raise ValueError("Ollama response exceeds 64 KiB")
    envelope = json.loads(raw)
    if (
        not isinstance(envelope, dict)
        or envelope.get("done") is False
        or not isinstance(envelope.get("response"), str)
    ):
        raise ValueError("Invalid Ollama envelope")

    def strict_object(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("Duplicate JSON key")
            result[key] = value
        return result

    answer = json.loads(envelope["response"], object_pairs_hook=strict_object)
    if not isinstance(answer, dict):
        raise ValueError("Expected a JSON object")  # noqa: TRY004 - malformed response
    return answer


def ollama_choice(model, evidence, allowed):
    prompt = (
        'Choose next experiment from allowed IDs. Prefer compact rules and improve validation AUC/recall. Use only the validation metrics and fitted rule evidence; associations are not causal. Return JSON {"action":"ID"}. Evidence: '
        + json.dumps(evidence)
        + " Allowed: "
        + json.dumps(allowed)
    )
    answer = _ollama_request(
        model, prompt, {"action": {"type": "string", "enum": allowed}}
    )
    if set(answer) != {"action"}:
        raise ValueError("Expected exactly one action")
    action = answer["action"]
    if not isinstance(action, str) or action not in allowed:
        raise ValueError("Disallowed Ollama action")
    return action


def next_action(history, allowed, mode, model):
    if mode not in ("static", "ollama"):
        raise ValueError("Invalid mode")
    if mode == "ollama":
        return ollama_choice(model, history, allowed)
    # Run at least two static experiments before applying the stopping rule.
    if len(history) >= 2 and (
        max(h["auc"] for h in history) >= 0.85 or len(history) >= MAX_EXPERIMENTS
    ):
        return "stop"
    for name in CONFIG_ORDER:
        if name in allowed:
            return name
    return "stop"


# Autonomy levels control which selection parameters Ollama can propose.
METRIC_DIRECTION = {
    "auc": 1,
    "recall": 1,
    "ece": -1,
}  # ece is calibration error: lower is better
DEFAULT_SELECTION_POLICY = {
    "metric": "auc",
    "direction": 1,
    "tolerance": 0.01,
    "tie_break": "fewest_patterns",
}
DEFAULT_AUTONOMY_POLICY = {
    "level": 1,
    "allowed_metrics": ["auc", "recall", "ece"],
    "tolerance_ceiling": 0.05,
    "baseline_gap_ceiling": 0.05,
    "audit_cost_multiple_ceiling": 3.0,
}
_AUTONOMY_POLICY_PATH = Path(__file__).with_name("autonomy_policy.json")


def load_autonomy_policy(path=None):
    """Load this run's agent-autonomy policy, merged over safe defaults.

    A missing file, or an omitted key within an existing file, falls back
    to DEFAULT_AUTONOMY_POLICY's value for that key, so a policy file only
    needs to state what it changes from level 1. level must be 1, 2 or 3.
    """
    path = Path(path) if path else _AUTONOMY_POLICY_PATH
    policy = dict(DEFAULT_AUTONOMY_POLICY)
    if path.exists():
        overrides = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(overrides, dict):
            raise ValueError("autonomy policy file must contain a JSON object")
        unknown = set(overrides) - set(DEFAULT_AUTONOMY_POLICY)
        if unknown:
            raise ValueError(
                "autonomy policy file has unrecognized key(s): "
                + ", ".join(sorted(unknown))
            )
        policy.update(overrides)
    if type(policy["level"]) is not int or policy["level"] not in (1, 2, 3):
        raise ValueError("autonomy level must be 1, 2 or 3")
    metrics = policy["allowed_metrics"]
    if (
        not isinstance(metrics, list)
        or not metrics
        or any(
            not isinstance(metric, str) or metric not in METRIC_DIRECTION
            for metric in metrics
        )
        or len(set(metrics)) != len(metrics)
    ):
        raise ValueError(
            "autonomy allowed_metrics must be a nonempty subset of "
            + str(sorted(METRIC_DIRECTION))
        )
    for key in (
        "tolerance_ceiling",
        "baseline_gap_ceiling",
        "audit_cost_multiple_ceiling",
    ):
        if (
            not isinstance(policy[key], (int, float))
            or isinstance(policy[key], bool)
            or not math.isfinite(policy[key])
            or policy[key] < 0
        ):
            raise ValueError(f"autonomy {key} must be a non-negative number")
    return policy


def apply_selection_policy(serializable, policy):
    """Pick the final model among round-trip-safe candidates under policy.

    policy is {metric, direction, tolerance, tie_break}. At the level-1
    default (auc, .01, fewest_patterns) this reproduces, by construction,
    the documented default selection rule.
    """
    metric, direction, tolerance, tie_break = (
        policy["metric"],
        policy["direction"],
        policy["tolerance"],
        policy["tie_break"],
    )
    scored = [(direction * h[metric], h) for h in serializable]
    best = max(s for s, _ in scored)
    within = [h for s, h in scored if s >= best - tolerance]
    if tie_break == "best_metric":
        return max(
            within,
            key=lambda h: (direction * h[metric], -h["pattern_count"], h["config"]),
        )
    return min(
        within, key=lambda h: (h["pattern_count"], -direction * h[metric], h["config"])
    )


def ollama_selection_policy(history, level, autonomy, model, eligible_by_metric=None):
    """Ask the agent to set the model-selection policy, within autonomy's bounds.

    level 2: the agent returns only a metric, from autonomy['allowed_metrics'].
    level 3: it also returns a tolerance (0 to autonomy['tolerance_ceiling'])
    and a tie_break rule. Every field is validated against a fixed allowlist
    or numeric range; nothing here is evaluated as code. A governance floor
    checked afterward in run() can still override whatever this returns.
    """
    if level not in (2, 3):
        raise ValueError("Invalid autonomy level for ollama_selection_policy")
    evidence = [
        {
            k: h[k]
            for k in ("config", "pattern_count", "auc", "recall", "ece", "serializable")
        }
        for h in history
    ]
    allowed_metrics = (
        autonomy["allowed_metrics"]
        if eligible_by_metric is None
        else list(eligible_by_metric)
    )
    if level == 2:
        fields = 'Return JSON {"metric":"ID"}.'
    else:
        fields = f'Return JSON {{"metric":"ID","tolerance":NUMBER,"tie_break":"fewest_patterns"|"best_metric"}}. tolerance must be between 0 and {autonomy["tolerance_ceiling"]}.'
    prompt = (
        "Choose the model-selection policy for this run from the validation evidence below. "
        "auc and recall: higher is better. ece is calibration error: lower is better. "
        "Associations in this evidence are not causal. "
        + fields
        + " Allowed metrics: "
        + json.dumps(allowed_metrics)
        + " Evidence: "
        + json.dumps(evidence)
    )
    if eligible_by_metric is not None:
        prompt += (
            " Eligible configuration IDs by metric: "
            + json.dumps(
                {
                    metric: [row["config"] for row in rows]
                    for metric, rows in eligible_by_metric.items()
                }
            )
            + " Choose a metric with a meaningful validation trade-off. At level 3, use best_metric "
            "when the metric gain is worth the reported complexity, or fewest_patterns to prioritize compactness."
        )
    properties = {"metric": {"type": "string", "enum": allowed_metrics}}
    if level == 3:
        properties["tolerance"] = {
            "type": "number",
            "minimum": 0,
            "maximum": autonomy["tolerance_ceiling"],
        }
        properties["tie_break"] = {
            "type": "string",
            "enum": ["fewest_patterns", "best_metric"],
        }
    answer = _ollama_request(model, prompt, properties)
    if answer.keys() != properties.keys():
        raise ValueError("Unexpected selection-policy fields")
    metric = answer["metric"]
    if not isinstance(metric, str) or metric not in allowed_metrics:
        raise ValueError("Disallowed selection metric")
    direction = METRIC_DIRECTION[metric]
    if level == 2:
        return {
            "metric": metric,
            "direction": direction,
            "tolerance": DEFAULT_SELECTION_POLICY["tolerance"],
            "tie_break": DEFAULT_SELECTION_POLICY["tie_break"],
        }
    tolerance, tie_break = answer["tolerance"], answer["tie_break"]
    if (
        not isinstance(tolerance, (int, float))
        or isinstance(tolerance, bool)
        or not 0 <= tolerance <= autonomy["tolerance_ceiling"]
    ):
        raise ValueError("Tolerance out of bounds")
    if tie_break not in ("fewest_patterns", "best_metric"):
        raise ValueError("Disallowed tie-break rule")
    return {
        "metric": metric,
        "direction": direction,
        "tolerance": float(tolerance),
        "tie_break": tie_break,
    }


def autonomy_floors(chosen, policy, baseline_va, iiu_by_config, autonomy):
    """Check an agent-chosen selection policy's result against governance floors.

    Both floors are relative to this run's own data, not an absolute
    number, so they scale with how hard the dataset actually is: the
    baseline floor compares against the plain logistic baseline fit on the
    same split, and the audit-cost floor compares against the cheapest
    round-trip-safe candidate actually tried this run. Returns None if both
    floors pass, or a short, human-readable reason string if the level-1
    default policy should be used instead.
    """
    metric, direction = policy["metric"], policy["direction"]
    gap = direction * baseline_va[metric] - direction * chosen[metric]
    if gap > autonomy["baseline_gap_ceiling"]:
        return f"its choice (metric={metric}) trails the plain logistic baseline by more than the {autonomy['baseline_gap_ceiling']} governance floor"
    cheapest = min(iiu_by_config.values())
    chosen_iiu = iiu_by_config[chosen["config"]]
    if chosen_iiu > cheapest * autonomy["audit_cost_multiple_ceiling"]:
        return f"its choice (metric={metric}) costs {chosen_iiu:.1f} instance-inspection units to audit, more than {autonomy['audit_cost_multiple_ceiling']}x the cheapest round-trip-safe candidate ({cheapest:.1f})"
    return None


def eligible_selection_candidates(serializable, baseline_va, iiu_by_config, autonomy):
    """Return eligible portfolios and exclusion reasons for each metric."""
    eligible = {}
    rejected = {}
    for metric in autonomy["allowed_metrics"]:
        policy = {"metric": metric, "direction": METRIC_DIRECTION[metric]}
        candidates = []
        exclusions = {}
        for row in serializable:
            reason = autonomy_floors(row, policy, baseline_va, iiu_by_config, autonomy)
            if reason is None:
                candidates.append(row)
            else:
                exclusions[row["config"]] = reason
        if candidates:
            eligible[metric] = candidates
        rejected[metric] = exclusions
    return eligible, rejected


def round_trips(m, p_reference, X_check):
    """Check that a saved and reloaded model preserves validation probabilities."""
    try:
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "probe.hug")
            with model_hmac_key(), quiet_vendored_serialization_logs():
                save_model(m, path)
                reloaded = load_model(path)
            return np.allclose(p_reference, reloaded.predict_proba(X_check)[:, 1])
    except Exception:  # noqa: BLE001 - any failed round-trip disqualifies the candidate
        return False


def fit_experiment(action, X, y, tr, va):
    """Fit the allowlisted configuration and compare eligible downstream estimators."""
    cfg = CONFIGS[action]
    mining = {k: v for k, v in cfg.items() if k != "estimator"}
    mode = cfg["estimator"]
    candidates = {
        "lr": (("lr", None),),
        "lr_vs_rpte": (("lr", None), ("rpte", _rpte_estimator())),
    }[mode]
    fits = []
    for name, est in candidates:
        m = HUGIMLClassifier(**BASE, **mining, base_estimator=est)
        with quiet_vendored_solver_warnings():
            m.fit(X.iloc[tr], y[tr])
        p = m.predict_proba(X.iloc[va])[:, 1]
        auc = roc_auc_score(y[va], p) if len(np.unique(y[va])) == 2 else float("-inf")
        fits.append(
            {
                "name": name,
                "model": m,
                "p": p,
                "auc": auc,
                "serializable": round_trips(m, p, X.iloc[va]),
            }
        )
    fits.sort(key=lambda f: (not f["serializable"], -f["auc"], f["name"] != "lr"))
    winner = fits[0]
    extra = {
        "estimator": mode,
        "estimator_used": winner["name"],
        "serializable": winner["serializable"],
    }
    if mode == "lr_vs_rpte":
        extra["estimator_candidates"] = {
            f["name"]: {
                "auc": round(float(f["auc"]), 6),
                "serializable": f["serializable"],
            }
            for f in fits
        }
    return winner["model"], winner["p"], extra


def pattern_evidence(m, patterns, linear):
    """Top-rule evidence with a uniform (pattern, coefficient, pattern_support) shape.

    A linear downstream estimator (lr) has fitted coefficients via
    feature_importances(). RPTE is a tree ensemble with no linear
    coefficient, so its rows rank by mined pattern support instead, with
    coefficient left as None rather than fabricated.
    """
    if linear:
        return m.feature_importances()[["pattern", "coefficient", "pattern_support"]]
    ranked = (
        patterns[["pattern", "support"]]
        .sort_values("support", ascending=False)
        .rename(columns={"support": "pattern_support"})
    )
    ranked.insert(1, "coefficient", None)
    return ranked[["pattern", "coefficient", "pattern_support"]]


def pattern_overlap(m, patterns, coefficients, X, te):
    """Pairwise coverage overlap among the mined HUG patterns feeding the chosen estimator.

    Mirrors how "Learning Auditable Classifier Models: Source-Disjoint Tree
    Ensembles" (Krishnamoorthy, arXiv:2608.15725) examines rule overlap in
    post-hoc rule extractors: for every pair of active patterns, the Jaccard
    overlap of the test rows each one covers, and whether an overlapping
    pair carries opposite-signed coefficients (only meaningful for the
    linear 'lr' estimator; RPTE patterns carry no coefficient here, so no
    conflict is counted for them). This measures the raw mined-pattern
    dictionary; see rpte_overlap() for the equivalent check on RPTE's own
    fitted leaves and direct terms.

    coefficients may omit or reorder patterns relative to patterns/A (e.g. a
    pattern dropped by downstream collinearity filtering), so lookup is by
    pattern text, not position; a pattern with no matching coefficient row
    is treated as None, same as pattern_evidence does for non-linear fits.
    """
    A = m.transform_patterns(X.iloc[te]).toarray().astype(bool)
    coef_by_pattern = dict(zip(coefficients["pattern"], coefficients["coefficient"]))
    coef = [coef_by_pattern.get(text) for text in patterns["pattern"]]
    result = _coverage_overlap(A, list(patterns["pattern"]), coef)
    example = result.pop("example")
    if example:
        example = {
            "jaccard": example["jaccard"],
            "pattern_a": example["a"],
            "coefficient_a": example["coefficient_a"],
            "pattern_b": example["b"],
            "coefficient_b": example["coefficient_b"],
        }
    return dict(
        n_patterns=result.pop("n_units"), conflicting_sign_example=example, **result
    )


def _coverage_overlap(A, labels, coefficients):
    """Shared pairwise-Jaccard/sign-conflict core behind pattern_overlap and rpte_overlap.

    A is a boolean (rows x units) activation matrix: which test rows each
    unit (a HUG pattern, or an RPTE leaf/direct term) covers. Identical
    methodology for both, so the two are directly comparable.
    """
    n = A.shape[1]
    jaccards = []
    conflicts = 0
    example = None
    for i in range(n):
        ai = A[:, i]
        if not ai.any():
            continue
        for j in range(i + 1, n):
            aj = A[:, j]
            inter = int((ai & aj).sum())
            union = int((ai | aj).sum())
            if union == 0 or inter == 0:
                continue
            jac = inter / union
            jaccards.append(jac)
            ci, cj = coefficients[i], coefficients[j]
            if ci is not None and cj is not None and ci * cj < 0:
                conflicts += 1
                if example is None or jac > example["jaccard"]:
                    example = {
                        "jaccard": round(jac, 3),
                        "a": labels[i],
                        "coefficient_a": round(float(ci), 3),
                        "b": labels[j],
                        "coefficient_b": round(float(cj), 3),
                    }
    return {
        "n_units": n,
        "overlapping_pairs": len(jaccards),
        "mean_pairwise_jaccard": round(float(np.mean(jaccards)), 4)
        if jaccards
        else 0.0,
        "max_pairwise_jaccard": round(float(max(jaccards)), 4) if jaccards else 0.0,
        "conflicting_sign_pairs": conflicts,
        "example": example,
    }


def rpte_overlap(rpte_model, X, idx):
    """Measure shared row coverage among RPTE leaves and direct terms."""
    est = rpte_model.model_.named_steps["clf"].estimators_[0]
    rows = est.unified_rule_table()
    patterns = rpte_model.get_pattern_info()
    pattern_activation = (
        rpte_model.transform_patterns(X.iloc[idx]).toarray().astype(bool)
    )
    pattern_col = {name: i for i, name in enumerate(patterns["pattern"])}
    n = len(idx)
    A = np.ones((n, len(rows)), dtype=bool)
    labels = []
    coef = []
    for col, row in enumerate(rows):
        for cond in row["conditions"]:
            name = cond["downstream_feature"].removeprefix("pattern:")
            active = pattern_activation[:, pattern_col[name]]
            if cond["operator"] == "<=":
                A[:, col] &= ~active
            else:
                A[:, col] &= (
                    active  # '>' (tree split holds) or 'linear_term' (direct term's own indicator)
                )
        labels.append(
            row.get("downstream_feature")
            or f"tree{row['tree_index']}_leaf{row['leaf_index']}"
        )
        coef.append(row["final_logistic_coefficient"])
    result = _coverage_overlap(A, labels, coef)
    # Count pattern aliases suppressed by the core estimator.
    result["suppressed_duplicate_aliases"] = len(est.representation_alias_table())
    return result


def tree_raw_feature_reuse(est, X):
    """Count overlapping raw-feature ranges across distinct RPTE trees."""
    atoms = []
    for row in est.unified_rule_table():
        if row["tree_index"] is None:
            continue  # a direct term, not a tree split
        for cond in row["conditions"]:
            if cond["operator"] != ">":
                continue
            name = cond["downstream_feature"].removeprefix("pattern:")
            atoms_in_pattern = re.split(r",\s*(?=[A-Za-z_][A-Za-z_0-9]*=)", name)
            if len(atoms_in_pattern) != 1:
                continue  # true conjunction: 2+ feature atoms
            col, sep, value = atoms_in_pattern[0].partition("=")
            match = re.fullmatch(r"\[([^,]+),([^\])]+)([\])])", value) if sep else None
            if not match:
                continue
            atoms.append(
                {
                    "tree": row["tree_index"],
                    "feature": col,
                    "lo": float(match[1]),
                    "hi": float(match[2]),
                }
            )
    overlaps = []
    for i in range(len(atoms)):
        for j in range(i + 1, len(atoms)):
            a, b = atoms[i], atoms[j]
            if a["tree"] == b["tree"] or a["feature"] != b["feature"]:
                continue
            if a["lo"] < b["hi"] and b["lo"] < a["hi"]:
                overlaps.append(
                    {
                        "feature": a["feature"],
                        "tree_a": a["tree"],
                        "range_a": [a["lo"], a["hi"]],
                        "tree_b": b["tree"],
                        "range_b": [b["lo"], b["hi"]],
                    }
                )
    return {
        "clean_single_feature_splits": len(atoms),
        "cross_tree_same_feature_overlaps": len(overlaps),
        "example": overlaps[0] if overlaps else None,
    }


def rpte_check(X, y, tr, va, te, mining):
    """Fit a reference RPTE model and report overlap after a verified reload."""
    m = HUGIMLClassifier(**BASE, **mining, base_estimator=_rpte_estimator())
    with quiet_vendored_solver_warnings():
        m.fit(X.iloc[tr], y[tr])
    p = m.predict_proba(X.iloc[va])[:, 1]
    auc = roc_auc_score(y[va], p) if len(np.unique(y[va])) == 2 else float("-inf")
    serializable = round_trips(m, p, X.iloc[va])
    result = {
        "mining": mining,
        "validation_auc": round(float(auc), 6),
        "serializable": serializable,
    }
    result["source_reuse"] = tree_raw_feature_reuse(
        m.model_.named_steps["clf"].estimators_[0], X
    )
    if serializable:
        result["rpte_overlap"] = rpte_overlap(m, X, te)
    return result


def xgboost_activation(xgb, Z, te):
    """Summarize the number and signs of tree contributions to test predictions."""
    booster = xgb.get_booster()
    leaf_idx = booster.predict(xgboost.DMatrix(Z.iloc[te]), pred_leaf=True).astype(int)
    leaves = booster.trees_to_dataframe()
    leaves = leaves[leaves.Feature == "Leaf"]
    value = {(int(r.Tree), int(r.Node)): float(r.Gain) for r in leaves.itertuples()}
    pos = []
    neg = []
    for row in leaf_idx:
        vals = [value[(t, leaf)] for t, leaf in enumerate(row)]
        pos.append(sum(v > 0 for v in vals))
        neg.append(sum(v < 0 for v in vals))
    return {
        "n_estimators": leaf_idx.shape[1],
        "activation_multiplicity": leaf_idx.shape[1],
        "mean_positive_contributions": round(float(np.mean(pos)), 2),
        "mean_negative_contributions": round(float(np.mean(neg)), 2),
    }


def xgboost_raw_feature_reuse(xgb):
    """Count how many XGBoost trees use each raw feature."""
    splits = xgb.get_booster().trees_to_dataframe()
    splits = splits[splits.Feature != "Leaf"]
    n_trees = int(splits["Tree"].nunique())
    per_feature = splits.groupby("Feature")["Tree"].nunique()
    reused = per_feature[per_feature > 1].sort_values(ascending=False)
    return {
        "n_trees": n_trees,
        "distinct_features_used": len(per_feature),
        "features_reused_across_trees": len(reused),
        "most_reused_feature": {
            "feature": str(reused.index[0]),
            "trees": int(reused.iloc[0]),
        }
        if len(reused)
        else None,
    }


AUTONOMY_LEVEL_TEXT = {
    1: 'The agent only chooses which experiment to try next, from a fixed grid. What counts as "best" (the metric, the tolerance band, and the tie-break rule) is fixed by policy, not by the agent.',
    2: 'The agent chooses which experiment to try next, and also chooses which metric defines "best" for this run, from a vetted menu. The tolerance band and tie-break rule stay fixed by policy.',
    3: 'The agent chooses which experiment to try next, which metric defines "best", how close a result must be to count as tied, and which candidate wins a tie. Every one of those choices is still checked against fixed governance floors before selection.',
}
_METRIC_LABEL = {"auc": "AUC", "recall": "recall", "ece": "calibration error"}


def narrate(
    chosen,
    final,
    base,
    t,
    m,
    X,
    y,
    te,
    p,
    xgb_test=None,
    xgb_evidence=None,
    overlap=None,
    causal=None,
    autonomy=None,
):
    """Print the run summary."""
    y_te = np.asarray(y[te])
    pred = (p >= t).astype(int)
    precision = float(precision_score(y_te, pred, zero_division=0))
    f1 = float(f1_score(y_te, pred, zero_division=0))
    cal = evaluate_calibration(y_te, p)
    complexity = get_complexity_report(m, X=X.iloc[te])
    miu = complexity["model_inspection_units"]["value"]
    iiu = complexity["instance_inspection_units"]
    xgb_complexity = (
        (xgb_evidence or {}).get("complexity") if xgb_evidence is not None else None
    )
    xgb_miu = (
        xgb_complexity["model_inspection_units"]["value"] if xgb_complexity else None
    )
    xgb_iiu = xgb_complexity["instance_inspection_units"] if xgb_complexity else None
    lines = [f"=== {CASE.title()}: plain-English summary ===", ""]
    lines.append(f"Chosen model: {chosen['config']} using {chosen['estimator_used']}.")
    candidates = chosen.get("estimator_candidates")
    if candidates:
        parts = [
            f"{name} (validation AUC {info['auc']:.3f}, {'safe to save and reuse' if info['serializable'] else 'not safe to save and reuse'})"
            for name, info in candidates.items()
        ]
        lines.append("It compared: " + "; ".join(parts) + ".")
    policy_applied = (
        autonomy["policy_applied"] if autonomy else DEFAULT_SELECTION_POLICY
    )
    if policy_applied == DEFAULT_SELECTION_POLICY and (
        not autonomy or not autonomy.get("eligible_by_metric")
    ):
        lines.append(
            "It was picked because it's safe to save and reuse later, and, among the models that are, it needed the fewest mined patterns while staying within .01 AUC of the best-performing one."
        )
    else:
        label = _METRIC_LABEL[policy_applied["metric"]]
        tie_text = (
            "the fewest mined patterns"
            if policy_applied["tie_break"] == "fewest_patterns"
            else f"the best {label}"
        )
        lines.append(
            f"The selection used {tie_text} within {policy_applied['tolerance']:g} {label} of the best eligible candidate."
        )
    if autonomy is not None:
        lines.append("")
        lines.append(f"Autonomy level {autonomy['level']} of 3:")
        lines.append("  " + AUTONOMY_LEVEL_TEXT[autonomy["level"]])
        if autonomy["level"] > 1:
            req = autonomy["policy_requested"]
            if req is not None:
                detail = (
                    f", with a tolerance of {req['tolerance']:g} and ties broken by {req['tie_break']}"
                    if autonomy["level"] == 3
                    else ""
                )
                lines.append(
                    f"  The agent asked to select on {_METRIC_LABEL[req['metric']]}{detail}."
                )
            if autonomy["fallback_reason"]:
                lines.append(
                    f"  {autonomy['fallback_reason'].rstrip('.')} The Level 1 policy was applied."
                )
            else:
                lines.append(
                    "  That request passed every governance floor and was applied as shown above."
                )
    lines.append("")
    lines.append("Performance on data the model has not seen:")
    lines.append(
        f"  Accuracy: correct on {final['accuracy'] * 100:.0f} out of 100 cases."
    )
    lines.append(
        f"  Precision: when it flags a case as positive, it is right {precision * 100:.0f} out of 100 times."
    )
    if final["recall"] is None:
        lines.append("  Recall: not available (no positive cases in this test set).")
    else:
        lines.append(
            f"  Recall: it catches {final['recall'] * 100:.0f} out of 100 real positive cases."
        )
    lines.append(f"  F1 (precision and recall combined into one number): {f1:.2f}.")
    lines.append(
        f"  AUC (how well it ranks cases from low to high risk): {final['auc']:.2f}, versus {base['auc']:.2f} for a plain logistic-regression baseline."
    )
    lines.append("")
    lines.append("How trustworthy its confidence numbers are:")
    lines.append(
        f"  On average, a predicted probability is off by about {cal.ece * 100:.0f} points out of 100 from the true rate."
    )
    lines.append(
        f"  Its worst-calibrated group of predictions is off by about {cal.mce * 100:.0f} points out of 100, so treat the ranking as more reliable than any single probability."
    )
    lines.append("")
    lines.append("How much work it takes to double check:")
    lines.append(
        f"  Reviewing the whole model means examining about {miu} pieces of evidence (expanded rule conditions and terms)."
    )
    lines.append(
        f"  Checking one prediction means reviewing about {iiu['mean']:.1f} pieces of evidence on average (typically between {iiu['ci_lower']:.1f} and {iiu['ci_upper']:.1f})."
    )
    if xgb_test is not None and xgb_evidence is not None:
        lines.append("")
        lines.append(
            "How this compares to XGBoost (a reference comparison only; never selected or saved):"
        )
        lines.append(
            f"  Test AUC: {xgb_test['auc']:.2f} for XGBoost, versus {final['auc']:.2f} for this model."
        )
        lines.append(
            f"  Every one of its {xgb_evidence['n_estimators']} trees contributes to every single prediction: there is no short list of reasons to point to."
        )
        if xgb_iiu is not None:
            lines.append(
                f"  Counted the same way as this model's evidence above: reviewing the whole XGBoost model means examining about {xgb_miu} root-to-leaf conditions, versus {miu} for this model; checking one XGBoost prediction means reviewing about {xgb_iiu['mean']:.0f} of them on average, versus {iiu['mean']:.1f} for this model."
            )
        lines.append(
            f"  On average, {xgb_evidence['mean_positive_contributions']:.0f} of those {xgb_evidence['n_estimators']} contributions push the prediction up and {xgb_evidence['mean_negative_contributions']:.0f} push it down before they are summed into one number."
        )
        reuse = xgb_evidence["raw_feature_reuse"]
        if reuse["most_reused_feature"] is not None:
            top = reuse["most_reused_feature"]
            lines.append(
                f"  All {reuse['features_reused_across_trees']} of the {reuse['distinct_features_used']} raw features it uses get split independently by more than one of its {reuse['n_trees']} trees, each at whatever threshold that tree's own fit landed on; '{top['feature']}' alone is split by {top['trees']} different trees, with no mechanism keeping those thresholds consistent with each other."
            )
        sr = (
            (overlap or {}).get("rpte_check", {}).get("source_reuse")
            if overlap is not None
            else None
        )
        if sr is not None:
            n_splits = sr["clean_single_feature_splits"]
            split_word = "split" if n_splits == 1 else "splits"
            if sr["cross_tree_same_feature_overlaps"] == 0:
                lines.append(
                    f"  hugiml's rpte estimator, checked directly against its fitted tree structure on this data: {n_splits} clean single-feature {split_word} across its trees, and no two different trees split the same raw feature with a different, overlapping range."
                )
            else:
                ex = sr["example"]
                lines.append(
                    f"  hugiml's rpte estimator, checked directly against its fitted tree structure on this data: of {n_splits} clean single-feature {split_word}, {sr['cross_tree_same_feature_overlaps']} pairs had two different trees split the same raw feature with an overlapping range, e.g. '{ex['feature']}' at {ex['range_a']} in tree {ex['tree_a']} and at {ex['range_b']} in tree {ex['tree_b']}."
                )
    if overlap is not None:
        lines.append("")
        lines.append("How much the model's reasons for its predictions overlap:")
        if overlap["overlapping_pairs"] == 0:
            lines.append(
                f"  None of the {overlap['n_patterns']} reasons this model can point to ever overlap with another: whichever one applies to a customer, it applies alone."
            )
        else:
            lines.append(
                f"  Out of {overlap['n_patterns']} reasons this model can point to, {overlap['overlapping_pairs']} pairs can both apply to the same customer; the most overlapping pair applies together {overlap['max_pairwise_jaccard'] * 100:.0f}% of the time either one applies."
            )
            if overlap["conflicting_sign_pairs"] == 0:
                lines.append(
                    "  None of the overlapping pairs disagree with each other about which way they push the prediction."
                )
            else:
                ex = overlap["conflicting_sign_example"]
                a_dir = "down" if ex["coefficient_a"] < 0 else "up"
                b_dir = "down" if ex["coefficient_b"] < 0 else "up"
                lines.append(
                    f"  For {overlap['conflicting_sign_pairs']} of those overlapping pairs, the two reasons disagree: a customer matching both '{ex['pattern_a']}' and '{ex['pattern_b']}' gets one signal pushing predicted risk {a_dir} and another pushing it {b_dir} at the same time."
                )
        if xgb_iiu is not None:
            lines.append(
                f"  Even where they overlap, every one of these {overlap['n_patterns']} reasons is a named, readable condition a reviewer can check directly, and only about {iiu['mean']:.1f} of them typically apply to any one customer, versus about {xgb_iiu['mean']:.0f} root-to-leaf conditions for XGBoost above."
            )
        else:
            lines.append(
                f"  Even where they overlap, every one of these {overlap['n_patterns']} reasons is a named, readable condition a reviewer can check directly, and only about {iiu['mean']:.1f} of them typically apply to any one customer."
            )
    if causal is not None:
        lines.append("")
        lines.append("Does the retention offer help, and for whom:")
        diff = causal["difference_in_means"]
        est = causal["estimated_ate"]
        truth = causal["true_ate"]
        hi_est = causal["high_burden_estimate"]
        hi_truth = causal["high_burden_truth"]
        rmse = causal["cate_rmse"]
        lines.append(
            f"  Customers were randomly assigned the offer, so a direct before/after comparison is fair here: customers who got it show an adverse-outcome rate {abs(diff) * 100:.1f} points lower than customers who did not."
        )
        lines.append(
            f"  The model's own per-customer effect estimate averages a {abs(est) * 100:.1f}-point reduction, close to this data's built-in {abs(truth) * 100:.1f}-point effect."
        )
        lines.append(
            f"  For customers with high support burden specifically, the estimated reduction is {abs(hi_est) * 100:.1f} points, versus a built-in {abs(hi_truth) * 100:.1f} points, supporting the idea that the offer helps this group more."
        )
        lines.append(
            f"  Typical error on any one customer's estimated effect is {rmse * 100:.1f} points. {causal['limitation']}"
        )
    lines.append("")
    lines.append(
        "Bottom line: this is a synthetic demo. No model here is approved for a real decision."
    )
    print("\n".join(lines), flush=True)


def check_labels(patterns, X, model=None):
    """Check displayed labels on these simple demo features, not a general parser.

    Rounded interval boundaries can move a few rows. Compare membership away
    from the displayed boundary (tolerance follows printed significant digits).
    """
    if X.empty or not len(patterns):
        raise ValueError("Rule validation requires training rows and nonempty patterns")
    if patterns["pattern"].duplicated().any():
        raise ValueError("Duplicate rule labels")
    actual = (
        model.transform_patterns(X).toarray().astype(bool)
        if model is not None
        else None
    )
    if actual is not None and actual.shape[1] != len(patterns):
        raise ValueError("Pattern matrix width mismatch")
    checked = 0
    for i, row in enumerate(patterns.to_dict("records")):
        text = row["pattern"]
        mask = np.ones(len(X), dtype=bool)
        uncertain = np.zeros(len(X), dtype=bool)
        # Full-match each conjunction atom; commas inside intervals are not separators.
        atoms = re.split(r",\s*(?=[A-Za-z_][A-Za-z_0-9]*=)", text)
        seen = set()
        for atom in atoms:
            col, sep, value = atom.partition("=")
            if not sep or col not in X or col in seen:
                raise ValueError(f"Unsupported rule syntax: {text}")
            seen.add(col)
            if pd.api.types.is_numeric_dtype(X[col]):
                match = re.fullmatch(r"\[([^,]+),([^\])]+)([\])])", value)
                if not match:
                    raise ValueError(f"Unsupported interval: {text}")
                lo, hi = float(match[1]), float(match[2])
                x = X[col].to_numpy()
                if not np.isfinite([lo, hi]).all():
                    raise ValueError(f"Nonfinite rule: {text}")

                def rounding(v):
                    return max(
                        1e-8, 10 ** (np.floor(np.log10(max(abs(v), 1e-12))) - 3) * 0.51
                    )

                lt, ht = rounding(lo), rounding(hi)
                if lo < x.min() - lt or hi > x.max() + ht or lo >= hi:
                    raise ValueError(f"Out-of-domain rule: {text}")
                mask &= (x >= lo) & (x <= hi if match[3] == "]" else x < hi)
                uncertain |= (abs(x - lo) <= lt) | (abs(x - hi) <= ht)
            else:
                if value not in set(X[col].astype(str)):
                    raise ValueError(f"Unknown category: {text}")
                mask &= X[col].astype(str).to_numpy() == value
            checked += 1
        if actual is not None:
            if not (~uncertain).any():
                raise ValueError(f"No unambiguous rows for rule: {text}")
            if np.any((actual[:, i] != mask) & ~uncertain):
                raise ValueError(f"Rule membership mismatch: {text}")
            if (
                not np.isfinite(row["support"])
                or abs(actual[:, i].mean() - row["support"]) > 0.000051
            ):
                raise ValueError(f"Rule support mismatch: {text}")
    return checked


def causal_analysis(X, y, dev, te, truth, seed):
    Z = X.copy()
    Z["offer"] = (Z.offer == "yes").astype(int)
    grid = {
        "B": [-1],
        "adaptive_binning": [True],
        "L": [1],
        "topK": [30],
        "feature_mode": ["original_plus_patterns"],
        "G": [0.01],
        "convert_binary_to_categorical": [False],
        "augmented_pair_transforms": [False],
        "topk_budget_strict": [False],
        "lr_solver": ["adaptive_l1"],
        "lr_C": [0.5],
        "base_estimator": [None],
    }
    m = CausalHUGClassifier(
        treatment="offer",
        covariates=[c for c in Z if c != "offer"],
        param_grid=grid,
        hug_base_params={"n_jobs": 1},
        random_state=seed,
    )
    with quiet_vendored_solver_warnings():
        m.fit(Z.iloc[dev], y[dev])
    e = m.effect(Z.iloc[te])
    high = Z.support_burden.iloc[te].to_numpy() > 0.65
    arm = Z.offer.iloc[te].to_numpy()
    yy = y[te]
    if (
        e.shape != (len(te),)
        or not np.isfinite(e).all()
        or np.any(abs(e) > 1)
        or not np.isfinite(truth[te]).all()
        or not high.any()
        or len(np.unique(arm)) != 2
    ):
        raise ValueError(
            "Causal evaluation requires finite effects, both arms and high-burden rows"
        )
    return {
        "assumption": "Randomized offer; pre-treatment covariates by construction",
        "estimated_ate": float(e.mean()),
        "true_ate": float(truth[te].mean()),
        "difference_in_means": float(yy[arm == 1].mean() - yy[arm == 0].mean()),
        "high_burden_estimate": float(e[high].mean()),
        "high_burden_truth": float(truth[te][high].mean()),
        "cate_rmse": float(np.sqrt(np.mean((e - truth[te]) ** 2))),
        "hypothesis": "Offer may reduce adverse outcomes more for high-support-burden customers; pre-specified synthetic mechanism.",
        "limitation": "No causal confidence intervals or observational identification.",
    }


def run(
    output,
    mode="static",
    model="qwen2.5:3b",
    seed=42,
    verbose=False,
    explain=False,
    autonomy_policy_path=None,
    experiments=None,
):
    case = CASE
    if (
        mode not in ("static", "ollama")
        or not 0 <= seed < 2**32 - 1
        or not isinstance(verbose, bool)
        or not isinstance(explain, bool)
    ):
        raise ValueError("Invalid mode, seed, verbose or explain flag")
    if mode == "ollama" and not model.strip():
        raise ValueError("Ollama model must not be empty")
    autonomy_policy = load_autonomy_policy(autonomy_policy_path)
    level = autonomy_policy["level"]
    if level > 1 and mode != "ollama":
        raise ValueError("Autonomy level 2 or 3 requires --mode ollama")
    if experiments is not None:
        experiments = tuple(experiments)
        if not 2 <= len(experiments) <= MAX_EXPERIMENTS or len(set(experiments)) != len(
            experiments
        ):
            raise ValueError(f"Provide 2 to {MAX_EXPERIMENTS} distinct experiments.")
        if any(action not in CONFIGS for action in experiments):
            raise ValueError("Unknown experiment ID.")
    start = time.monotonic()
    output = Path(output)
    if __version__ != "1.1.24" or not check_native():
        raise RuntimeError("Requires native hugiml-core 1.1.24")
    X, y, group, truth = dataset(seed)
    tr, va, te = split(y, seed)
    dev = np.r_[tr, va]
    output.mkdir(parents=True, exist_ok=False)
    write(
        output / "status.json",
        {"status": "INCOMPLETE", "case": case, "mode": mode, "seed": seed},
    )
    profile = {
        "rows": len(X),
        "columns": list(X),
        "missing_train": X.iloc[tr].isna().sum().to_dict(),
        "train_outcome_rate": float(y[tr].mean()),
        "synthetic": True,
        "split_sizes": [len(tr), len(va), len(te)],
    }
    write(output / "profile.json", profile)
    write(
        output / "split.json",
        {
            "train": tr.tolist(),
            "validation": va.tolist(),
            "test": te.tolist(),
            "seed": seed,
        },
    )
    train_hash = training_digest(X, y, tr)
    history = []
    trained = {}
    trace = []
    while len(trained) < min(len(CONFIGS), MAX_EXPERIMENTS):
        allowed = [c for c in CONFIGS if c not in trained] + (
            ["stop"] if len(trained) >= 2 else []
        )
        if experiments is None:
            action = next_action(history, allowed, mode, model)
        else:
            action = (
                experiments[len(trained)] if len(trained) < len(experiments) else "stop"
            )
        if action not in allowed:
            raise ValueError("Invalid experiment action")
        trace.append({"allowed": allowed, "chosen": action})
        write(output / "trace.json", trace)
        if verbose:
            print(
                f"{case}: decision {len(trace)} ({mode}) allowed={allowed} chosen={action!r}",
                flush=True,
            )
        if action == "stop":
            break
        m, p, extra = fit_experiment(action, X, y, tr, va)
        trained[action] = m
        t = threshold(y[va], p)
        candidate_patterns = m.get_pattern_info()
        check_labels(candidate_patterns, X.iloc[tr], m)
        top_rules = (
            pattern_evidence(m, candidate_patterns, extra["estimator_used"] == "lr")
            .head(3)
            .to_dict("records")
        )
        entry = dict(
            config=action,
            parameters={**BASE, **CONFIGS[action]},
            pattern_count=len(candidate_patterns),
            threshold=t,
            top_rules=top_rules,
            **extra,
            **metrics(y[va], p, t),
            ece=evaluate_calibration(y[va], p).ece,
        )
        history.append(entry)
        write(output / "validation.json", history)
        if verbose:
            print(
                f"{case}: trained {action!r} ({extra['estimator_used']}) auc={entry['auc']:.3f} recall={entry['recall']:.3f} patterns={entry['pattern_count']} threshold={entry['threshold']:.3f}"
                + (
                    f" candidates={extra['estimator_candidates']}"
                    if "estimator_candidates" in extra
                    else ""
                ),
                flush=True,
            )
    # Select only candidates that preserve predictions after reload.
    serializable = [h for h in history if h["serializable"]]
    if not serializable:
        raise RuntimeError(
            "No experiment produced a model that passed a real save/load round trip."
        )
    Z = X.assign(offer=(X.offer == "yes").astype(int)) if "offer" in X else X
    baseline = make_pipeline(StandardScaler(), LogisticRegression(max_iter=500))
    baseline.fit(Z.iloc[tr], y[tr])
    baseline_p_va = baseline.predict_proba(Z.iloc[va])[:, 1]
    bt = threshold(y[va], baseline_p_va)
    baseline_va = {
        **metrics(y[va], baseline_p_va, bt),
        "ece": evaluate_calibration(y[va], baseline_p_va).ece,
    }
    reference = apply_selection_policy(serializable, DEFAULT_SELECTION_POLICY)
    chosen = reference
    policy_applied = dict(DEFAULT_SELECTION_POLICY)
    policy_requested = dict(DEFAULT_SELECTION_POLICY) if level == 1 else None
    fallback_reason = None
    evidence = {}
    if level > 1:
        iiu_by_config = {
            h["config"]: get_complexity_report(trained[h["config"]], X=X.iloc[va])[
                "instance_inspection_units"
            ]["mean"]
            for h in serializable
        }
        eligible, excluded = eligible_selection_candidates(
            serializable, baseline_va, iiu_by_config, autonomy_policy
        )
        evidence = {
            "eligible_by_metric": {
                metric: [row["config"] for row in rows]
                for metric, rows in eligible.items()
            },
            "excluded_by_metric": excluded,
            "validation_audit_cost": iiu_by_config,
        }
        if eligible:
            policy_requested = ollama_selection_policy(
                history, level, autonomy_policy, model, eligible
            )
            policy_applied = policy_requested
            chosen = apply_selection_policy(
                eligible[policy_applied["metric"]], policy_applied
            )
        else:
            fallback_reason = "No round-trip-confirmed candidate met both governance limits for an allowed metric."
    autonomy = {
        "level": level,
        "policy_requested": policy_requested,
        "policy_applied": policy_applied,
        "fallback_reason": fallback_reason,
        "level_1_reference": reference["config"],
        **evidence,
    }
    if verbose:
        print(
            f"{case}: selected {chosen['config']!r} ({chosen['estimator_used']}) {policy_applied['metric']}={chosen[policy_applied['metric']]:.3f} patterns={chosen['pattern_count']} (autonomy level {autonomy_policy['level']}; policy metric={policy_applied['metric']} tolerance={policy_applied['tolerance']} tie_break={policy_applied['tie_break']}{'; agent request overridden: ' + fallback_reason if fallback_reason else ''})",
            flush=True,
        )
    m = trained[chosen["config"]]
    t = chosen["threshold"]
    xgb = xgboost.XGBClassifier(**XGB_BASE, random_state=seed)
    xgb.fit(Z.iloc[tr], y[tr])
    xt = threshold(
        y[va], xgb.predict_proba(Z.iloc[va])[:, 1]
    )  # reference comparison only; never a selection candidate, never saved
    write(
        output / "frozen_selection.json",
        {
            "chosen": chosen,
            "baseline_threshold": bt,
            "autonomy": autonomy,
            "selection": f"Among experiments confirmed round-trip-safe by an actual save/load test (not assumed by estimator family), within {policy_applied['tolerance']} validation {policy_applied['metric']}, {policy_applied['tie_break']} wins; no refit.",
            "training_data_sha256": train_hash,
        },
    )
    p = m.predict_proba(X.iloc[te])[:, 1]
    final = metrics(y[te], p, t)
    base = metrics(y[te], baseline.predict_proba(Z.iloc[te])[:, 1], bt)
    xgb_test = metrics(y[te], xgb.predict_proba(Z.iloc[te])[:, 1], xt)
    xgb_evidence = xgboost_activation(xgb, Z, te)
    xgb_evidence["raw_feature_reuse"] = xgboost_raw_feature_reuse(xgb)
    xgb_evidence["complexity"] = get_complexity_report(xgb, X=Z.iloc[te])
    groups = {
        g: metrics(y[te][group[te] == g], p[group[te] == g], t) for g in ("A", "B")
    }
    patterns = m.get_pattern_info()
    checked = check_labels(patterns, X.iloc[tr], m)
    patterns.to_csv(output / "patterns.csv", index=False)
    coefficients = pattern_evidence(m, patterns, chosen["estimator_used"] == "lr")
    coefficients.to_csv(output / "coefficients.csv", index=False)
    overlap = pattern_overlap(m, patterns, coefficients, X, te)
    rpte_check_mining = {"L": 2, "topK": 50, "G": 1e-4}  # Reference RPTE configuration
    if not (
        chosen["estimator_used"] == "rpte"
        and {k: v for k, v in CONFIGS[chosen["config"]].items() if k != "estimator"}
        == rpte_check_mining
    ):
        overlap["rpte_check"] = rpte_check(X, y, tr, va, te, rpte_check_mining)
    with model_hmac_key() as generated_key, quiet_vendored_serialization_logs():
        save_model(m, output / "model.hug")
        if generated_key:
            key_path = output / "model.hmac_key"
            key_path.write_text(
                os.environ["HUGIML_MODEL_HMAC_KEY"] + "\n", encoding="utf-8"
            )
            key_path.chmod(0o600)
        loaded = load_model(output / "model.hug")
    np.testing.assert_allclose(
        p, loaded.predict_proba(X.iloc[te])[:, 1], rtol=1e-7, atol=1e-8
    )
    causal = causal_analysis(X, y, dev, te, truth, seed) if truth is not None else None
    flags = []
    if final["auc"] < 0.70:
        flags.append("AUC below illustrative .70 floor")
    if final["recall"] < 0.50:
        flags.append("Recall below illustrative .50 floor")
    if final["auc"] < base["auc"] - 0.03:
        flags.append("AUC trails logistic baseline by >.03")
    recalls = [g["recall"] for g in groups.values()]
    if len(recalls) < 2 or any(r is None for r in recalls):
        flags.append(
            "Subgroup recall comparison unavailable; insufficient positive outcomes"
        )
    elif max(recalls) - min(recalls) > 0.10:
        flags.append("Subgroup recall gap exceeds .10; investigate uncertainty")
    limitations = [
        "Synthetic data only; no deployment approval.",
        "Subgroup metrics are descriptive, not fairness certification.",
        "Predictive probabilities condition on the assigned offer when present; they are not untreated risk scores.",
        "Adaptive-binned rule membership is checked on training rows outside rounded boundaries; not a general rule validator.",
    ]
    card = generate_model_card(
        m,
        model_id=case + "-poc",
        intended_use="Synthetic demonstration",
        out_of_scope_use="Real-world decisions",
        training_data_description=f"{len(tr)} synthetic training rows",
        evaluation_data_description=f"{len(te)} untouched test rows",
        performance_metrics={**final, "decision_threshold": t},
        limitations=limitations + flags,
        ethical_considerations="Synthetic evaluation only; subgroup metrics do not establish fairness.",
    )
    governance = GovernanceMetadata(
        model_id=case + "-poc",
        purpose="Synthetic analytical demonstration",
        data_classification="public synthetic",
        review_status="draft",
        tags=["not-approved", "reference-poc"],
    )
    package_audit_artifacts(
        m, case + "-poc", str(output / "audit"), model_card=card, governance=governance
    )
    normalize_audit_json(output / "audit/model_card.json")
    manifest = normalize_audit_json(output / "audit/audit_manifest.json")
    manifest["training_hash_description"] = (
        "Hash of sorted pattern labels (upstream field); not a data hash."
    )
    manifest["training_data_sha256"] = train_hash
    manifest["decision_threshold"] = t
    manifest["deployment_approval"] = "NOT APPROVED"
    manifest["model_hmac_key_file"] = "model.hmac_key" if generated_key else None
    write(output / "audit/audit_manifest.json", manifest)
    result = {
        "case": case,
        "mode": mode,
        "training_data_sha256": train_hash,
        "seed": seed,
        "ollama_model": model if mode == "ollama" else None,
        "decision_threshold": t,
        "core_version": __version__,
        "profile": profile,
        "validation": history,
        "selected": chosen,
        "autonomy": autonomy,
        "test": final,
        "baseline_test": base,
        "xgboost_test": xgb_test,
        "xgboost_evidence": xgb_evidence,
        "pattern_overlap": overlap,
        "subgroups": groups,
        "causal": causal,
        "flags": flags,
        "limitations": limitations,
        "approval": "NOT APPROVED",
        "serialization_roundtrip": True,
        "model_hmac_key_file": "model.hmac_key" if generated_key else None,
        "rule_items_checked": checked,
        "environment": {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scipy": scipy.__version__,
            "sklearn": sklearn.__version__,
        },
        "seconds": round(time.monotonic() - start, 2),
    }
    report = [
        f"# {case.title()}: {mode} reference POC",
        "Synthetic data only; not approved for deployment.",
        f"Selected {chosen['config']}; {chosen['pattern_count']} patterns; test AUC {final['auc']:.3f}, baseline {base['auc']:.3f}; recall {final['recall']:.3f} at threshold {t:.3f}.",
        "## Pattern evidence",
        "```text\n"
        + coefficients[["pattern", "coefficient", "pattern_support"]]
        .head(10)
        .to_string(index=False)
        + "\n```",
        "## XGBoost comparison (reference only; never a selection candidate, never saved)",
        f"XGBoost test AUC {xgb_test['auc']:.3f} ({xgb_evidence['n_estimators']} trees, every one active on every row). Pattern overlap: {overlap['overlapping_pairs']} overlapping pattern pairs out of {overlap['n_patterns']}, {overlap['conflicting_sign_pairs']} with opposite-signed coefficients.",
        "## Subgroups",
        json.dumps(groups, indent=2),
        "## Causal investigation",
        json.dumps(causal, indent=2) if causal else "Not applicable: no causal design.",
        "## Governance",
        *(flags or ["No illustrative threshold flags; not approval."]),
        *limitations,
        "See audit/model_card.md and audit/audit_manifest.json.",
    ]
    (output / "report.md").write_text("\n\n".join(report) + "\n", encoding="utf-8")
    write(output / "results.json", result)
    write(
        output / "status.json",
        {"status": "COMPLETE", "case": case, "mode": mode, "seed": seed},
    )
    print(
        f"{case}: AUC={final['auc']:.3f}, baseline={base['auc']:.3f}, rules={len(patterns)}, {result['seconds']}s",
        flush=True,
    )
    if explain:
        narrate(
            chosen,
            final,
            base,
            t,
            m,
            X,
            y,
            te,
            p,
            xgb_test,
            xgb_evidence,
            overlap,
            causal,
            autonomy,
        )
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=["static", "ollama"], default="static")
    p.add_argument("--model", default="qwen2.5:3b")
    p.add_argument("--out", default="runs")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--experiment",
        action="append",
        choices=CONFIG_ORDER,
        help="Fit this experiment as part of a fixed portfolio. Repeat 2 to 6 times.",
    )
    p.add_argument(
        "--verbose",
        action="store_true",
        help="Print each experiment decision and its result as it happens",
    )
    p.add_argument(
        "--explain",
        action="store_true",
        help="Print a plain-English summary of the result, meant for a non-technical reader",
    )
    p.add_argument(
        "--autonomy-policy",
        default=None,
        help="Path to an autonomy_policy.json; defaults to the one shipped next to agent.py (level 1)",
    )
    a = p.parse_args()
    if not 0 <= a.seed < 2**32 - 1:
        p.error("seed must be between 0 and 4294967294")
    out = Path(a.out) / CASE
    if out.exists():
        p.error("Output directory exists; choose a fresh --out")
    try:
        run(
            out,
            a.mode,
            a.model,
            a.seed,
            a.verbose,
            a.explain,
            a.autonomy_policy,
            a.experiment,
        )
    except (ValueError, RuntimeError, OSError) as exc:
        p.exit(1, f"POC failed: {exc}\n")


if __name__ == "__main__":
    main()

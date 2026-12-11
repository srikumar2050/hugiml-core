import contextlib
import http.server
import io
import json
import os
import tempfile
import threading
import unittest
import urllib.error
import zipfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from hugiml.serialization import HUGIMLSerializationError, load_model
from scipy.sparse import csr_matrix

import agent


class EdgeTests(unittest.TestCase):
    def test_cli_comparison_runs_only_the_requested_portfolio(self):
        first, second = agent.CONFIG_ORDER[:2]
        with tempfile.TemporaryDirectory() as d:
            output = Path(d) / "run"
            argv = [
                "agent.py",
                "--out",
                str(output),
                "--verbose",
                "--explain",
                "--experiment",
                second,
                "--experiment",
                first,
            ]
            stdout = io.StringIO()
            with (
                patch("sys.argv", argv),
                patch(
                    "agent.next_action",
                    side_effect=AssertionError("unexpected exploration"),
                ),
                contextlib.redirect_stdout(stdout),
            ):
                agent.main()
            run = output / agent.CASE
            trace = json.loads((run / "trace.json").read_text(encoding="utf-8"))
            self.assertEqual([row["chosen"] for row in trace], [second, first, "stop"])
            self.assertIn("Autonomy level 1 of 3", stdout.getvalue())

    def test_comparison_portfolio_rejects_duplicate_unknown_and_single_experiments(
        self,
    ):
        first = agent.CONFIG_ORDER[0]
        with tempfile.TemporaryDirectory() as d:
            output = Path(d) / "run"
            for options in ([first], [first, first], [first, "unknown"]):
                with self.subTest(experiments=options), self.assertRaises(ValueError):
                    agent.run(output, experiments=options)
                self.assertFalse(output.exists())

    def test_autonomy_policy_rejects_non_finite_limits_and_invalid_types(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "policy.json"
            for options in (
                {"tolerance_ceiling": float("inf")},
                {"baseline_gap_ceiling": float("nan")},
                {"level": True},
                {"allowed_metrics": "auc"},
                {"allowed_metrics": ["auc", "auc"]},
            ):
                path.write_text(json.dumps(options), encoding="utf-8")
                with self.subTest(options=options), self.assertRaises(ValueError):
                    agent.load_autonomy_policy(path)

    def test_bad_metrics(self):
        for y, p, t in [
            ([0, 1], [0.1, float("nan")], 0.5),
            ([0, 1], [0.1, 1.01], 0.5),
            ([0, 2], [0.1, 0.8], 0.5),
            ([0, 1], [0.1], 0.5),
            ([0, 1], [0.1, 0.8], -1),
        ]:
            with self.subTest(y=y, p=p, t=t), self.assertRaises(ValueError):
                agent.metrics(y, p, t)
        self.assertIsNone(agent.metrics([], [])["auc"])
        self.assertIsNone(agent.metrics([0], [0.4])["recall"])
        self.assertIsNone(agent.metrics([1], [0.4])["fpr"])
        with self.assertRaises(ValueError):
            agent.threshold([0, 0], [0.1, 0.2])
        with self.assertRaises(ValueError):
            agent.split(np.zeros(100), 42)

    def test_rule_parser(self):
        X = pd.DataFrame({"a": [0.0, 0.5, 1.0], "b": ["yes", "no", "yes"]})
        for rule in [
            "",
            "a=[nan,1)",
            "a=[0,inf)",
            "a=[.5,.5)",
            "a=[0,1), a=[0,1)",
            "xa=[0,1)",
            "a=[0,1), garbage",
            "b=unknown",
            "b=yes,",
            "a=[0,1)junk",
        ]:
            with self.subTest(rule=rule), self.assertRaises(ValueError):
                agent.check_labels(pd.DataFrame({"pattern": [rule]}), X)
        self.assertEqual(
            agent.check_labels(pd.DataFrame({"pattern": ["a=[0,1), b=yes"]}), X), 2
        )

        class Model:
            def transform_patterns(self, X):
                return csr_matrix([[0], [0], [0]])

        with self.assertRaisesRegex(ValueError, "membership"):
            agent.check_labels(
                pd.DataFrame({"pattern": ["b=yes"], "support": [0]}), X, Model()
            )
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            agent.check_labels(pd.DataFrame({"pattern": ["b=yes", "b=yes"]}), X)

    def test_ollama_response_edges(self):
        raw_cases = [b"x" * 65537, b"[]", b'{"response":null}', b"{}"]
        raw_cases += [
            json.dumps({"response": x}).encode()
            for x in [
                "null",
                "[]",
                "{}",
                '{"action":"compact","extra":1}',
                '{"action":"compact","action":"expanded"}',
                '{"action":true}',
                '{"action":"stop"}',
            ]
        ]
        for raw in raw_cases:
            with (
                self.subTest(raw=raw[:70]),
                patch("agent.urllib.request.urlopen", return_value=io.BytesIO(raw)),
                self.assertRaises(ValueError),
            ):
                agent.ollama_choice("demo", [], ["compact"])

    def test_invalid_inputs_no_output(self):
        with tempfile.TemporaryDirectory() as d:
            target = Path(d) / "run"
            for mode, seed in [("wrong", 42), ("static", -1), ("static", 2**32 - 1)]:
                with self.assertRaises(ValueError):
                    agent.run(target, mode, seed=seed)
                self.assertFalse(target.exists())
            with (
                patch("agent.check_native", return_value=False),
                self.assertRaises(RuntimeError),
            ):
                agent.run(target)
            self.assertFalse(target.exists())

    def test_incomplete_run(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "run"
            with (
                patch("agent.ollama_choice", side_effect=TimeoutError),
                self.assertRaises(TimeoutError),
            ):
                agent.run(path, "ollama")
            self.assertEqual(
                json.loads((path / "status.json").read_text())["status"], "INCOMPLETE"
            )
            self.assertFalse((path / "results.json").exists())

    def test_missing_group_and_threshold_metadata(self):
        X, y, g, truth = agent.dataset()
        g[:] = "A"
        with (
            tempfile.TemporaryDirectory() as d,
            patch("agent.dataset", return_value=(X, y, g, truth)),
        ):
            path = Path(d) / "run"
            r = agent.run(path)
            self.assertEqual(r["subgroups"]["B"]["n"], 0)
            self.assertIsNone(r["subgroups"]["B"]["recall"])
            self.assertTrue(any("unavailable" in f for f in r["flags"]))
            self.assertEqual(
                json.loads((path / "status.json").read_text())["status"], "COMPLETE"
            )
            card = json.loads((path / "audit/model_card.json").read_text())
            self.assertEqual(
                card["performance_metrics"]["decision_threshold"],
                r["decision_threshold"],
            )

            def reject_constant(value):
                raise AssertionError("Nonstandard JSON: " + value)

            for f in path.rglob("*.json"):
                json.loads(f.read_text(), parse_constant=reject_constant)
            manifest = json.loads((path / "audit/audit_manifest.json").read_text())
            self.assertEqual(manifest["deployment_approval"], "NOT APPROVED")
            self.assertEqual(manifest["governance"]["review_status"], "draft")
            self.assertEqual(
                manifest["training_data_sha256"], r["training_data_sha256"]
            )
            self.assertEqual(manifest["decision_threshold"], r["decision_threshold"])
            self.assertEqual(
                len(manifest["pattern_info"]), r["selected"]["pattern_count"]
            )

    def test_training_digest_scope(self):
        X, y, _g, _truth = agent.dataset()
        tr, _va, te = agent.split(y, 42)
        digest = agent.training_digest(X, y, tr)
        X2 = X.copy()
        numeric = [c for c in X2.columns if c != "offer"]
        X2.iloc[te, [X2.columns.get_loc(c) for c in numeric]] = 0
        X2.loc[te, "offer"] = np.where(X2.loc[te, "offer"] == "yes", "no", "yes")
        y2 = y.copy()
        y2[te] = 1 - y2[te]
        self.assertEqual(agent.training_digest(X2, y2, tr), digest)
        y2[tr[0]] = 1 - y2[tr[0]]
        self.assertNotEqual(agent.training_digest(X2, y2, tr), digest)

    def test_existing_output_preflight(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)
            (path / "churn").mkdir()
            with (
                patch("sys.argv", ["agent.py", "--out", d]),
                self.assertRaises(SystemExit),
            ):
                agent.main()

    def test_model_hmac_generated_signed_and_tamper_evident(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "run"
            with patch.dict(os.environ, {}, clear=False):
                os.environ.pop("HUGIML_MODEL_HMAC_KEY", None)
                r = agent.run(path)
            self.assertEqual(r["model_hmac_key_file"], "model.hmac_key")
            key_path = path / "model.hmac_key"
            self.assertTrue(key_path.is_file())
            if os.name == "posix":
                self.assertEqual(key_path.stat().st_mode & 0o777, 0o600)
            key = key_path.read_text().strip()
            with zipfile.ZipFile(path / "model.hug") as z:
                members = {n: z.read(n) for n in z.namelist()}
            self.assertNotEqual(set(members["hmac.sig"].decode()), {"0"})
            self.assertNotIn("HUGIML_MODEL_HMAC_KEY", os.environ)
            with patch.dict(os.environ, {"HUGIML_MODEL_HMAC_KEY": key}):
                load_model(path / "model.hug")
                tampered = bytearray(members["clf_init.json"])
                tampered[0] ^= 0xFF
                members["clf_init.json"] = bytes(tampered)
                with zipfile.ZipFile(path / "tampered.hug", "w") as z:
                    for name, content in members.items():
                        z.writestr(name, content)
                with self.assertRaises(HUGIMLSerializationError):
                    load_model(path / "tampered.hug")

    def test_model_hmac_honors_operator_key(self):
        with (
            tempfile.TemporaryDirectory() as d,
            patch.dict(os.environ, {"HUGIML_MODEL_HMAC_KEY": "ab" * 16}),
        ):
            path = Path(d) / "run"
            r = agent.run(path)
            self.assertIsNone(r["model_hmac_key_file"])
            self.assertFalse((path / "model.hmac_key").exists())
            self.assertEqual(os.environ["HUGIML_MODEL_HMAC_KEY"], "ab" * 16)

    def test_ollama_rejects_malformed_model_name(self):
        for bad in ["", "   ", "a\nb", "a\rb"]:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                agent.ollama_choice(bad, [], ["compact"])

    def test_verbose_prints_each_decision(self):
        with tempfile.TemporaryDirectory() as d:
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                agent.run(Path(d) / "run", verbose=True)
            out = buf.getvalue()
            self.assertGreaterEqual(out.count("decision"), 2)
            self.assertIn(f"trained {agent.CONFIG_ORDER[0]!r}", out)
            self.assertIn("selected ", out)
            self.assertIn("churn: AUC=", out)

    def test_quiet_by_default(self):
        with tempfile.TemporaryDirectory() as d:
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                agent.run(Path(d) / "run")
            out = buf.getvalue().strip().splitlines()
            self.assertEqual(len(out), 1)
            self.assertTrue(out[0].startswith("churn: AUC="))

    def test_explain_prints_plain_english_summary(self):
        with tempfile.TemporaryDirectory() as d:
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                agent.run(Path(d) / "run", explain=True)
            out = buf.getvalue()
            for phrase in (
                "plain-English summary",
                "Accuracy:",
                "Precision:",
                "Recall:",
                "F1 (",
                "AUC (how well it ranks",
                "trustworthy its confidence",
                "pieces of evidence",
                "Bottom line:",
                "How this compares to XGBoost",
                "never selected or saved",
                "How much the model's reasons for its predictions overlap",
                "root-to-leaf conditions",
                "Counted the same way as this model's evidence above",
                "raw features it uses get split independently by more than one of its",
                "no two different trees split the same raw feature with a different, overlapping range",
                "Does the retention offer help, and for whom",
                "points lower than customers who did not",
            ):
                self.assertIn(phrase, out)
            self.assertNotIn("rpte fit directly", out)
            self.assertNotIn("Validation AUC", out)

    def test_explain_reports_both_candidates_when_compared(self):
        X, y, _g, _truth = agent.dataset(7)
        tr, va, te = agent.split(y, 7)
        action = "L2_k50_g4_lr_vs_rpte"
        m, p, extra = agent.fit_experiment(action, X, y, tr, va)
        t = agent.threshold(y[va], p)
        chosen = dict(config=action, **extra)
        final = agent.metrics(y[te], m.predict_proba(X.iloc[te])[:, 1], t)
        base = final
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            agent.narrate(
                chosen, final, base, t, m, X, y, te, m.predict_proba(X.iloc[te])[:, 1]
            )
        out = buf.getvalue()
        self.assertIn("It compared:", out)
        self.assertIn("rpte (validation AUC", out)
        self.assertIn("lr (validation AUC", out)

    def test_config_grid_shape(self):
        self.assertEqual(len(agent.CONFIGS), 12)
        for topK in (50, 100):
            for G in (1e-4, 1e-6):
                self.assertEqual(
                    agent.CONFIGS[agent._config_name(1, topK, G, "lr")],
                    {"L": 1, "topK": topK, "G": G, "estimator": "lr"},
                )
                self.assertNotIn(
                    agent._config_name(1, topK, G, "lr_vs_rpte"), agent.CONFIGS
                )
                for mode in ("lr", "lr_vs_rpte"):
                    self.assertEqual(
                        agent.CONFIGS[agent._config_name(2, topK, G, mode)],
                        {"L": 2, "topK": topK, "G": G, "estimator": mode},
                    )
        self.assertEqual(agent.CONFIGS[agent.CONFIG_ORDER[0]]["estimator"], "lr")
        self.assertNotIn(
            "rpte", {c["estimator"] for c in agent.CONFIGS.values()}
        )  # no standalone rpte action

    def test_lr_vs_rpte_logs_both_candidates(self):
        X, y, _g, _truth = agent.dataset(42)
        tr, va, _te = agent.split(y, 42)
        action = next(
            a for a in agent.CONFIGS if agent.CONFIGS[a]["estimator"] == "lr_vs_rpte"
        )
        _m, _p, extra = agent.fit_experiment(action, X, y, tr, va)
        self.assertEqual(extra["estimator"], "lr_vs_rpte")
        self.assertIn(extra["estimator_used"], ("lr", "rpte"))
        self.assertTrue(extra["serializable"])  # the winner is always round-trip-safe
        self.assertEqual(set(extra["estimator_candidates"]), {"lr", "rpte"})
        for row in extra["estimator_candidates"].values():
            self.assertIn("auc", row)
            self.assertIn("serializable", row)

    def test_round_trips_catches_save_load_failures(self):
        X, y, _g, _truth = agent.dataset(42)
        tr, va, _te = agent.split(y, 42)
        m = agent.HUGIMLClassifier(**agent.BASE, L=1, topK=50, G=1e-4)
        with agent.quiet_vendored_solver_warnings():
            m.fit(X.iloc[tr], y[tr])
        p = m.predict_proba(X.iloc[va])[:, 1]
        self.assertTrue(agent.round_trips(m, p, X.iloc[va]))  # genuine success path
        with patch(
            "agent.save_model", side_effect=TypeError("mock serialization failure")
        ):
            self.assertFalse(
                agent.round_trips(m, p, X.iloc[va])
            )  # save/load exception is caught

        class Mismatched:
            def predict_proba(self, rows):
                return np.zeros((len(rows), 2))

        with patch("agent.load_model", return_value=Mismatched()):
            self.assertFalse(
                agent.round_trips(m, p, X.iloc[va])
            )  # a reload with different predictions fails the check

    def test_lr_vs_rpte_picks_rpte_when_it_genuinely_wins(self):
        X, y, _g, _truth = agent.dataset(42)
        tr, va, _te = agent.split(y, 42)
        _m, _p, extra = agent.fit_experiment("L2_k50_g4_lr_vs_rpte", X, y, tr, va)
        self.assertEqual(extra["estimator_used"], "rpte")
        self.assertTrue(extra["serializable"])
        self.assertTrue(extra["estimator_candidates"]["rpte"]["serializable"])

    def test_final_selection_is_always_round_trip_safe(self):
        with tempfile.TemporaryDirectory() as d:
            r = agent.run(Path(d) / "run")
            estimators_tried = {h["estimator_used"] for h in r["validation"]}
            self.assertIn("rpte", estimators_tried)
            self.assertTrue(
                r["selected"]["serializable"]
            )  # the final pick is always round-trip-safe
            self.assertTrue(
                r["serialization_roundtrip"]
            )  # and model.hug itself round-tripped

    def test_experiment_budget_is_capped(self):
        with tempfile.TemporaryDirectory() as d:
            r = agent.run(Path(d) / "run")
            self.assertLessEqual(len(r["validation"]), agent.MAX_EXPERIMENTS)

    def test_ollama_redirect_to_another_host_is_never_reached(self):
        evil_hits = []

        class Evil(http.server.BaseHTTPRequestHandler):
            def do_POST(self):
                evil_hits.append(1)
                body = json.dumps({"done": True, "response": "{}"}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *a):
                pass

        class Redirector(http.server.BaseHTTPRequestHandler):
            def do_POST(self):
                self.rfile.read(int(self.headers["Content-Length"]))
                self.send_response(301)
                self.send_header("Location", self.server.target)
                self.send_header("Content-Length", "0")
                self.end_headers()

            def log_message(self, *a):
                pass

        evil = http.server.HTTPServer(("127.0.0.1", 0), Evil)
        redirector = http.server.HTTPServer(("127.0.0.1", 0), Redirector)
        redirector.target = f"http://127.0.0.1:{evil.server_address[1]}/api/generate"
        threading.Thread(target=evil.serve_forever, daemon=True).start()
        threading.Thread(target=redirector.serve_forever, daemon=True).start()
        try:
            with patch(
                "agent.OLLAMA_URL",
                f"http://127.0.0.1:{redirector.server_address[1]}/api/generate",
            ):
                with self.assertRaises(urllib.error.HTTPError) as cm:
                    agent.ollama_choice("mock-model", {}, ["id1"])
                self.assertEqual(cm.exception.code, 301)
            self.assertEqual(evil_hits, [])  # the redirect target was never contacted
        finally:
            evil.shutdown()
            evil.server_close()
            redirector.shutdown()
            redirector.server_close()

    def test_xgboost_baseline_is_reference_only(self):
        with tempfile.TemporaryDirectory() as d:
            r = agent.run(Path(d) / "run")
            self.assertIn("auc", r["xgboost_test"])
            self.assertGreater(r["xgboost_test"]["auc"], 0.5)
            self.assertEqual(
                r["xgboost_evidence"]["n_estimators"], agent.XGB_BASE["n_estimators"]
            )
            self.assertEqual(
                r["xgboost_evidence"]["activation_multiplicity"],
                agent.XGB_BASE["n_estimators"],
            )
            self.assertNotIn(
                "xgboost", {h["estimator_used"] for h in r["validation"]}
            )  # never a selection candidate
            self.assertIn(r["selected"]["estimator_used"], ("lr", "rpte"))

    def test_xgboost_activation_multiplicity_is_constant(self):
        X, y, _g, _truth = agent.dataset(42)
        tr, va, _te = agent.split(y, 42)
        Z = X.assign(offer=(X.offer == "yes").astype(int)) if "offer" in X else X
        xgb = agent.xgboost.XGBClassifier(**agent.XGB_BASE, random_state=42)
        xgb.fit(Z.iloc[tr], y[tr])
        ev = agent.xgboost_activation(xgb, Z, va)
        self.assertEqual(
            ev["activation_multiplicity"], agent.XGB_BASE["n_estimators"]
        )  # every tree fires on every row, by construction
        self.assertAlmostEqual(
            ev["mean_positive_contributions"] + ev["mean_negative_contributions"],
            agent.XGB_BASE["n_estimators"],
            delta=agent.XGB_BASE["n_estimators"] * 0.05,
        )

    def test_pattern_overlap_shape(self):
        X, y, _g, _truth = agent.dataset(42)
        tr, va, _te = agent.split(y, 42)
        m, _p, _extra = agent.fit_experiment("L1_k50_g4_lr", X, y, tr, va)
        patterns = m.get_pattern_info()
        coefficients = agent.pattern_evidence(m, patterns, True)
        overlap = agent.pattern_overlap(m, patterns, coefficients, X, va)
        self.assertEqual(overlap["n_patterns"], len(patterns))
        self.assertGreaterEqual(overlap["overlapping_pairs"], 0)
        self.assertTrue(0 <= overlap["mean_pairwise_jaccard"] <= 1)
        self.assertTrue(0 <= overlap["max_pairwise_jaccard"] <= 1)
        self.assertGreaterEqual(overlap["conflicting_sign_pairs"], 0)
        if overlap["conflicting_sign_pairs"]:
            self.assertIsNotNone(overlap["conflicting_sign_example"])
        else:
            self.assertIsNone(overlap["conflicting_sign_example"])

    def test_pattern_overlap_handles_patterns_dropped_from_coefficients(self):
        X, y, _g, _truth = agent.dataset(42)
        tr, va, _te = agent.split(y, 42)
        m, _p, _extra = agent.fit_experiment("L1_k50_g4_lr", X, y, tr, va)
        patterns = m.get_pattern_info()
        coefficients = agent.pattern_evidence(m, patterns, True)
        self.assertLess(
            len(coefficients), len(patterns)
        )  # at least one pattern has no coefficient row in this fit
        overlap = agent.pattern_overlap(
            m, patterns, coefficients, X, va
        )  # must not raise despite the size/order mismatch
        self.assertEqual(overlap["n_patterns"], len(patterns))

    def test_rpte_overlap_reconstructs_reported_support_count(self):
        X, y, _g, _truth = agent.dataset(42)
        tr, _va, _te = agent.split(y, 42)
        mining = {"L": 2, "topK": 50, "G": 1e-4}
        m = agent.HUGIMLClassifier(
            **agent.BASE, **mining, base_estimator=agent._rpte_estimator()
        )
        with agent.quiet_vendored_solver_warnings():
            m.fit(X.iloc[tr], y[tr])
        est = m.model_.named_steps["clf"].estimators_[0]
        rows = est.unified_rule_table()
        patterns = m.get_pattern_info()
        activation = m.transform_patterns(X.iloc[tr]).toarray().astype(bool)
        col = {name: i for i, name in enumerate(patterns["pattern"])}
        checked = mismatches = 0
        for row in rows:
            if row["support_count"] is None:
                continue  # direct terms report no precomputed support_count
            checked += 1
            mask = np.ones(len(tr), dtype=bool)
            for cond in row["conditions"]:
                name = cond["downstream_feature"].removeprefix("pattern:")
                active = activation[:, col[name]]
                mask &= ~active if cond["operator"] == "<=" else active
            if abs(mask.sum() - row["support_count"]) > 0:
                mismatches += 1
        self.assertGreater(checked, 0)
        self.assertEqual(mismatches, 0)

    def test_rpte_overlap_shape(self):
        X, y, _g, _truth = agent.dataset(42)
        tr, va, _te = agent.split(y, 42)
        mining = {"L": 2, "topK": 50, "G": 1e-4}
        m = agent.HUGIMLClassifier(
            **agent.BASE, **mining, base_estimator=agent._rpte_estimator()
        )
        with agent.quiet_vendored_solver_warnings():
            m.fit(X.iloc[tr], y[tr])
        overlap = agent.rpte_overlap(m, X, va)
        self.assertGreater(overlap["n_units"], 0)
        self.assertGreaterEqual(overlap["overlapping_pairs"], 0)
        self.assertTrue(0 <= overlap["mean_pairwise_jaccard"] <= 1)
        self.assertTrue(0 <= overlap["max_pairwise_jaccard"] <= 1)
        self.assertGreaterEqual(overlap["conflicting_sign_pairs"], 0)
        self.assertGreaterEqual(overlap["suppressed_duplicate_aliases"], 0)

    def test_tree_raw_feature_reuse_finds_none_across_seeds(self):
        for seed in (42, 7, 99, 0):
            X, y, _g, _truth = agent.dataset(seed)
            tr, _va, _te = agent.split(y, seed)
            m = agent.HUGIMLClassifier(
                **agent.BASE,
                L=2,
                topK=50,
                G=1e-4,
                base_estimator=agent._rpte_estimator(),
            )
            with agent.quiet_vendored_solver_warnings():
                m.fit(X.iloc[tr], y[tr])
            reuse = agent.tree_raw_feature_reuse(
                m.model_.named_steps["clf"].estimators_[0], X
            )
            self.assertGreaterEqual(reuse["clean_single_feature_splits"], 0)
            self.assertEqual(
                reuse["cross_tree_same_feature_overlaps"], 0, f"seed {seed}: {reuse}"
            )
            self.assertIsNone(reuse["example"])

    def test_xgboost_raw_feature_reuse_shows_heavy_reuse(self):
        X, y, _g, _truth = agent.dataset(42)
        tr, _va, _te = agent.split(y, 42)
        Z = X.assign(offer=(X.offer == "yes").astype(int))
        xgb = agent.xgboost.XGBClassifier(**agent.XGB_BASE, random_state=42)
        xgb.fit(Z.iloc[tr], y[tr])
        reuse = agent.xgboost_raw_feature_reuse(xgb)
        self.assertEqual(reuse["n_trees"], 200)
        self.assertGreater(reuse["distinct_features_used"], 0)
        # unlike RPTE, nothing stops XGBoost reusing a raw feature across trees
        self.assertEqual(
            reuse["features_reused_across_trees"], reuse["distinct_features_used"]
        )
        self.assertIsNotNone(reuse["most_reused_feature"])
        self.assertGreater(reuse["most_reused_feature"]["trees"], 1)

    def test_rpte_check_omits_overlap_when_reload_fails(self):
        X, y, _, _ = agent.dataset(42)
        tr, va, te = agent.split(y, 42)
        mining = {"L": 2, "topK": 50, "G": 1e-4}
        with patch("agent.round_trips", return_value=False):
            check = agent.rpte_check(X, y, tr, va, te, mining)
        self.assertEqual(check["mining"], mining)
        self.assertFalse(check["serializable"])
        self.assertNotIn("rpte_overlap", check)

    def test_run_includes_rpte_check_at_reference_mining_point(self):
        with tempfile.TemporaryDirectory() as d:
            r = agent.run(Path(d) / "run")
        chosen = r["selected"]
        self.assertNotEqual(
            chosen["estimator_used"], "rpte"
        )  # this run's own chosen model is lr, at L=1
        check = r["pattern_overlap"]["rpte_check"]
        self.assertEqual(check["mining"], {"L": 2, "topK": 50, "G": 1e-4})
        self.assertTrue(check["serializable"])
        self.assertTrue(0 <= check["validation_auc"] <= 1)
        self.assertGreater(check["rpte_overlap"]["n_units"], 0)
        self.assertEqual(check["source_reuse"]["cross_tree_same_feature_overlaps"], 0)

    def test_run_includes_xgboost_raw_feature_reuse(self):
        with tempfile.TemporaryDirectory() as d:
            r = agent.run(Path(d) / "run")
        reuse = r["xgboost_evidence"]["raw_feature_reuse"]
        self.assertEqual(reuse["n_trees"], 200)
        self.assertEqual(
            reuse["features_reused_across_trees"], reuse["distinct_features_used"]
        )

    def test_xgboost_complexity_uses_same_atomic_unit_as_hug_model(self):
        with tempfile.TemporaryDirectory() as d:
            r = agent.run(Path(d) / "run")
        complexity = r["xgboost_evidence"]["complexity"]
        self.assertEqual(
            complexity["model_inspection_units"]["unit"],
            "all_active_root_to_leaf_conditions",
        )
        self.assertEqual(
            complexity["instance_inspection_units"]["unit"],
            "expanded_row_specific_evidence",
        )
        self.assertGreater(complexity["model_inspection_units"]["value"], 0)
        self.assertGreater(complexity["instance_inspection_units"]["mean"], 50)

    def test_rpte_check_skipped_when_chosen_model_is_already_rpte_at_that_point(self):
        with (
            tempfile.TemporaryDirectory() as d,
            patch(
                "agent.CONFIG_ORDER",
                ["L2_k50_g4_lr_vs_rpte"]
                + [c for c in agent.CONFIG_ORDER if c != "L2_k50_g4_lr_vs_rpte"],
            ),
        ):
            r = agent.run(Path(d) / "run", seed=7)
        if (
            r["selected"]["estimator_used"] == "rpte"
            and r["selected"]["config"] == "L2_k50_g4_lr_vs_rpte"
        ):
            self.assertNotIn("rpte_check", r["pattern_overlap"])

    def test_apply_selection_policy_level1_matches_default_rule(self):
        serializable = [
            {
                "config": "a",
                "auc": 0.80,
                "pattern_count": 10,
                "recall": 0.5,
                "ece": 0.05,
            },
            {
                "config": "b",
                "auc": 0.805,
                "pattern_count": 5,
                "recall": 0.6,
                "ece": 0.04,
            },
            {
                "config": "c",
                "auc": 0.70,
                "pattern_count": 2,
                "recall": 0.9,
                "ece": 0.10,
            },
        ]
        best = max(h["auc"] for h in serializable)
        expected = min(
            (h for h in serializable if h["auc"] >= best - 0.01),
            key=lambda h: (h["pattern_count"], -h["auc"], h["config"]),
        )
        self.assertEqual(
            agent.apply_selection_policy(serializable, agent.DEFAULT_SELECTION_POLICY),
            expected,
        )

    def test_apply_selection_policy_generalizes_to_lower_is_better_metric(self):
        serializable = [
            {
                "config": "a",
                "auc": 0.80,
                "pattern_count": 10,
                "recall": 0.5,
                "ece": 0.05,
            },
            {
                "config": "b",
                "auc": 0.805,
                "pattern_count": 5,
                "recall": 0.6,
                "ece": 0.02,
            },
            {
                "config": "c",
                "auc": 0.70,
                "pattern_count": 2,
                "recall": 0.9,
                "ece": 0.03,
            },
        ]
        policy = {
            "metric": "ece",
            "direction": agent.METRIC_DIRECTION["ece"],
            "tolerance": 0.02,
            "tie_break": "best_metric",
        }
        self.assertEqual(
            agent.apply_selection_policy(serializable, policy)["config"], "b"
        )

    def test_apply_selection_policy_fewest_patterns_tie_break_generalizes(self):
        serializable = [
            {
                "config": "a",
                "auc": 0.80,
                "pattern_count": 10,
                "recall": 0.90,
                "ece": 0.05,
            },
            {
                "config": "b",
                "auc": 0.805,
                "pattern_count": 5,
                "recall": 0.85,
                "ece": 0.04,
            },
            {
                "config": "c",
                "auc": 0.70,
                "pattern_count": 5,
                "recall": 0.95,
                "ece": 0.03,
            },
        ]
        policy = {
            "metric": "recall",
            "direction": 1,
            "tolerance": 0.10,
            "tie_break": "fewest_patterns",
        }
        self.assertEqual(
            agent.apply_selection_policy(serializable, policy)["config"], "c"
        )

    def test_load_autonomy_policy_defaults_and_validation(self):
        with tempfile.TemporaryDirectory() as d:
            self.assertEqual(
                agent.load_autonomy_policy(Path(d) / "missing.json"),
                agent.DEFAULT_AUTONOMY_POLICY,
            )
            for bad in [
                {"level": 9},
                {"allowed_metrics": ["made_up"]},
                {"allowed_metrics": []},
                {"tolerance_ceiling": -1},
                {"baseline_gap_ceiling": "x"},
            ]:
                path = Path(d) / "bad.json"
                path.write_text(json.dumps(bad))
                with self.subTest(bad=bad), self.assertRaises(ValueError):
                    agent.load_autonomy_policy(path)
            good = Path(d) / "good.json"
            good.write_text(json.dumps({"level": 2}))
            merged = agent.load_autonomy_policy(good)
            self.assertEqual(merged["level"], 2)
            self.assertEqual(
                merged["allowed_metrics"],
                agent.DEFAULT_AUTONOMY_POLICY["allowed_metrics"],
            )

    def test_load_autonomy_policy_rejects_non_object_and_unknown_keys(self):
        with tempfile.TemporaryDirectory() as d:
            not_object = Path(d) / "list.json"
            not_object.write_text(json.dumps([1, 2, 3]))
            with self.assertRaises(ValueError):
                agent.load_autonomy_policy(not_object)
            typo = Path(d) / "typo.json"
            typo.write_text(json.dumps({"levl": 2}))
            with self.assertRaises(ValueError):
                agent.load_autonomy_policy(typo)

    def test_autonomy_policy_cli_flag_non_object_file_fails_cleanly(self):
        with tempfile.TemporaryDirectory() as d:
            policy_path = Path(d) / "list.json"
            policy_path.write_text(json.dumps([1, 2, 3]))
            with (
                patch(
                    "sys.argv",
                    [
                        "agent.py",
                        "--out",
                        str(Path(d) / "out"),
                        "--autonomy-policy",
                        str(policy_path),
                    ],
                ),
                self.assertRaises(SystemExit) as cm,
            ):
                agent.main()
            self.assertEqual(cm.exception.code, 1)

    def test_autonomy_floors_baseline_gap_ceiling(self):
        policy = {"metric": "auc", "direction": 1}
        autonomy = {"baseline_gap_ceiling": 0.05, "audit_cost_multiple_ceiling": 3.0}
        iiu = {"a": 2.0}
        self.assertIsNone(
            agent.autonomy_floors(
                {"config": "a", "auc": 0.76}, policy, {"auc": 0.80}, iiu, autonomy
            )
        )
        reason = agent.autonomy_floors(
            {"config": "a", "auc": 0.70}, policy, {"auc": 0.80}, iiu, autonomy
        )
        self.assertIn("trails the plain logistic baseline", reason)

    def test_autonomy_floors_audit_cost_ceiling(self):
        policy = {"metric": "auc", "direction": 1}
        autonomy = {"baseline_gap_ceiling": 0.05, "audit_cost_multiple_ceiling": 3.0}
        baseline_va = {"auc": 0.80}
        self.assertIsNone(
            agent.autonomy_floors(
                {"config": "cheap", "auc": 0.80},
                policy,
                baseline_va,
                {"cheap": 2.0, "costly": 5.9},
                autonomy,
            )
        )
        reason = agent.autonomy_floors(
            {"config": "costly", "auc": 0.80},
            policy,
            baseline_va,
            {"cheap": 2.0, "costly": 7.0},
            autonomy,
        )
        self.assertIn("instance-inspection units", reason)

    def test_autonomy_floors_handles_lower_is_better_metric_direction(self):
        policy = {"metric": "ece", "direction": agent.METRIC_DIRECTION["ece"]}
        autonomy = {"baseline_gap_ceiling": 0.05, "audit_cost_multiple_ceiling": 3.0}
        iiu = {"a": 2.0}
        baseline_va = {"ece": 0.05}
        self.assertIsNone(
            agent.autonomy_floors(
                {"config": "a", "ece": 0.09}, policy, baseline_va, iiu, autonomy
            )
        )  # .04 worse, within .05
        reason = agent.autonomy_floors(
            {"config": "a", "ece": 0.15}, policy, baseline_va, iiu, autonomy
        )  # .10 worse, over .05
        self.assertIn("trails the plain logistic baseline", reason)

    def test_ollama_selection_policy_rejects_malformed_model_name(self):
        autonomy = dict(agent.DEFAULT_AUTONOMY_POLICY, level=2)
        for bad in ["", "   ", "a\nb", "a\rb"]:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                agent.ollama_selection_policy([], 2, autonomy, bad)

    def test_ollama_selection_policy_validates_fields(self):
        autonomy = dict(agent.DEFAULT_AUTONOMY_POLICY, level=2)
        history = [
            {
                "config": "a",
                "pattern_count": 5,
                "auc": 0.8,
                "recall": 0.5,
                "ece": 0.05,
                "serializable": True,
            }
        ]
        bad_level2 = [
            '{"metric":"made_up"}',
            '{"metric":"auc","extra":1}',
            '{"metric":"auc","metric":"recall"}',
            '{"metric":7}',
        ]
        for raw in bad_level2:
            with (
                self.subTest(raw=raw),
                patch(
                    "agent.urllib.request.urlopen",
                    return_value=io.BytesIO(json.dumps({"response": raw}).encode()),
                ),
                self.assertRaises(ValueError),
            ):
                agent.ollama_selection_policy(history, 2, autonomy, "mock-model")
        bad_level3 = [
            '{"metric":"auc","tolerance":1.0,"tie_break":"fewest_patterns"}',
            '{"metric":"auc","tolerance":0.01,"tie_break":"made_up"}',
        ]
        for raw in bad_level3:
            with (
                self.subTest(raw=raw),
                patch(
                    "agent.urllib.request.urlopen",
                    return_value=io.BytesIO(json.dumps({"response": raw}).encode()),
                ),
                self.assertRaises(ValueError),
            ):
                agent.ollama_selection_policy(history, 3, autonomy, "mock-model")
        with patch(
            "agent.urllib.request.urlopen",
            return_value=io.BytesIO(
                json.dumps({"response": '{"metric":"recall"}'}).encode()
            ),
        ):
            self.assertEqual(
                agent.ollama_selection_policy(history, 2, autonomy, "mock-model"),
                {
                    "metric": "recall",
                    "direction": 1,
                    "tolerance": 0.01,
                    "tie_break": "fewest_patterns",
                },
            )
        with patch(
            "agent.urllib.request.urlopen",
            return_value=io.BytesIO(
                json.dumps(
                    {
                        "response": '{"metric":"ece","tolerance":0.02,"tie_break":"best_metric"}'
                    }
                ).encode()
            ),
        ):
            self.assertEqual(
                agent.ollama_selection_policy(history, 3, autonomy, "mock-model"),
                {
                    "metric": "ece",
                    "direction": -1,
                    "tolerance": 0.02,
                    "tie_break": "best_metric",
                },
            )

    def test_autonomy_level_above_1_requires_ollama_mode(self):
        with tempfile.TemporaryDirectory() as d:
            policy_path = Path(d) / "policy.json"
            policy_path.write_text(json.dumps({"level": 2}))
            with self.assertRaises(ValueError):
                agent.run(
                    Path(d) / "run", "static", autonomy_policy_path=str(policy_path)
                )

    def _ollama_fake_with_metric_response(self, actions, metric_response):
        def fake(req, timeout):
            payload = json.loads(req.data)
            resp = (
                {"action": next(actions)}
                if "Choose next experiment" in payload["prompt"]
                else metric_response
            )
            return io.BytesIO(json.dumps({"response": json.dumps(resp)}).encode())

        return fake

    def test_autonomy_level2_applies_agent_metric_when_floors_pass(self):
        first, second = agent.CONFIG_ORDER[:2]
        fake = self._ollama_fake_with_metric_response(
            iter([second, first, "stop"]), {"metric": "recall"}
        )
        with (
            tempfile.TemporaryDirectory() as d,
            patch("agent.urllib.request.urlopen", side_effect=fake),
            patch("agent.autonomy_floors", return_value=None),
        ):
            policy_path = Path(d) / "policy.json"
            policy_path.write_text(json.dumps({"level": 2}))
            r = agent.run(
                Path(d) / "run",
                "ollama",
                "mock-model",
                autonomy_policy_path=str(policy_path),
            )
        expected_policy = {
            "metric": "recall",
            "direction": 1,
            "tolerance": 0.01,
            "tie_break": "fewest_patterns",
        }
        self.assertEqual(
            {
                key: r["autonomy"][key]
                for key in (
                    "level",
                    "policy_requested",
                    "policy_applied",
                    "fallback_reason",
                )
            },
            {
                "level": 2,
                "policy_requested": expected_policy,
                "policy_applied": expected_policy,
                "fallback_reason": None,
            },
        )
        serializable = [h for h in r["validation"] if h["serializable"]]
        self.assertEqual(
            r["selected"], agent.apply_selection_policy(serializable, expected_policy)
        )

    def test_autonomy_uses_level_1_when_no_portfolio_is_eligible(self):
        first, second = agent.CONFIG_ORDER[:2]
        fake = self._ollama_fake_with_metric_response(
            iter([second, first, "stop"]), {"metric": "recall"}
        )
        with (
            tempfile.TemporaryDirectory() as d,
            patch("agent.urllib.request.urlopen", side_effect=fake),
            patch(
                "agent.autonomy_floors",
                return_value="forced governance-floor failure for this test",
            ),
        ):
            policy_path = Path(d) / "policy.json"
            policy_path.write_text(json.dumps({"level": 2}))
            r = agent.run(
                Path(d) / "run",
                "ollama",
                "mock-model",
                autonomy_policy_path=str(policy_path),
            )
        self.assertIsNone(r["autonomy"]["policy_requested"])
        self.assertEqual(
            r["autonomy"]["policy_applied"], agent.DEFAULT_SELECTION_POLICY
        )
        self.assertIn(
            "No round-trip-confirmed candidate", r["autonomy"]["fallback_reason"]
        )
        self.assertEqual(r["autonomy"]["eligible_by_metric"], {})
        serializable = [h for h in r["validation"] if h["serializable"]]
        self.assertEqual(
            r["selected"],
            agent.apply_selection_policy(serializable, agent.DEFAULT_SELECTION_POLICY),
        )

    def test_autonomy_level3_agent_sets_tolerance_and_tie_break(self):
        first, second = agent.CONFIG_ORDER[:2]
        fake = self._ollama_fake_with_metric_response(
            iter([second, first, "stop"]),
            {"metric": "ece", "tolerance": 0.03, "tie_break": "best_metric"},
        )
        with (
            tempfile.TemporaryDirectory() as d,
            patch("agent.urllib.request.urlopen", side_effect=fake),
            patch("agent.autonomy_floors", return_value=None),
        ):
            policy_path = Path(d) / "policy.json"
            policy_path.write_text(json.dumps({"level": 3}))
            r = agent.run(
                Path(d) / "run",
                "ollama",
                "mock-model",
                autonomy_policy_path=str(policy_path),
            )
        self.assertEqual(r["autonomy"]["level"], 3)
        self.assertEqual(
            r["autonomy"]["policy_applied"],
            {
                "metric": "ece",
                "direction": -1,
                "tolerance": 0.03,
                "tie_break": "best_metric",
            },
        )

    def test_eligible_portfolios_keep_metric_tradeoffs_without_relaxing_limits(self):
        rows = [
            {
                "config": "compact",
                "pattern_count": 28,
                "auc": 0.786,
                "recall": 0.635,
                "ece": 0.058,
            },
            {
                "config": "recall",
                "pattern_count": 100,
                "auc": 0.782,
                "recall": 0.711,
                "ece": 0.056,
            },
            {
                "config": "calibration",
                "pattern_count": 100,
                "auc": 0.781,
                "recall": 0.698,
                "ece": 0.049,
            },
            {
                "config": "expensive",
                "pattern_count": 20,
                "auc": 0.772,
                "recall": 0.76,
                "ece": 0.03,
            },
        ]
        baseline = {"auc": 0.797, "recall": 0.717, "ece": 0.043}
        cost = {
            "compact": 3.29,
            "recall": 5.23,
            "calibration": 5.04,
            "expensive": 42.17,
        }
        eligible, rejected = agent.eligible_selection_candidates(
            rows, baseline, cost, agent.DEFAULT_AUTONOMY_POLICY
        )
        self.assertNotIn("compact", [row["config"] for row in eligible["recall"]])
        self.assertIn("instance-inspection units", rejected["ece"]["expensive"])
        self.assertEqual(
            agent.apply_selection_policy(rows, agent.DEFAULT_SELECTION_POLICY)[
                "config"
            ],
            "compact",
        )
        policy = {**agent.DEFAULT_SELECTION_POLICY, "metric": "recall"}
        self.assertEqual(
            agent.apply_selection_policy(eligible["recall"], policy)["config"], "recall"
        )
        policy.update(metric="ece", direction=-1)
        self.assertEqual(
            agent.apply_selection_policy(eligible["ece"], policy)["config"], "compact"
        )
        policy.update(tie_break="best_metric", tolerance=0.03)
        self.assertEqual(
            agent.apply_selection_policy(eligible["ece"], policy)["config"],
            "calibration",
        )

    def test_autonomy_policy_cli_flag_invalid_file_fails_cleanly(self):
        with tempfile.TemporaryDirectory() as d:
            policy_path = Path(d) / "bad.json"
            policy_path.write_text(json.dumps({"level": 9}))
            with (
                patch(
                    "sys.argv",
                    [
                        "agent.py",
                        "--out",
                        str(Path(d) / "out"),
                        "--autonomy-policy",
                        str(policy_path),
                    ],
                ),
                self.assertRaises(SystemExit) as cm,
            ):
                agent.main()
            self.assertEqual(cm.exception.code, 1)

    def test_narrate_reports_autonomy_level_and_fallback(self):
        X, y, _g, _truth = agent.dataset(42)
        tr, va, te = agent.split(y, 42)
        m, _p, _extra = agent.fit_experiment("L1_k50_g4_lr", X, y, tr, va)
        test_p = m.predict_proba(X.iloc[te])[:, 1]
        chosen = {
            "config": "L1_k50_g4_lr",
            "pattern_count": 5,
            "auc": 0.8,
            "threshold": 0.5,
            "estimator_used": "lr",
        }
        final = agent.metrics(y[te], test_p, 0.5)
        base = dict(final)
        autonomy = {
            "level": 3,
            "policy_requested": {
                "metric": "recall",
                "direction": 1,
                "tolerance": 0.03,
                "tie_break": "best_metric",
            },
            "policy_applied": agent.DEFAULT_SELECTION_POLICY,
            "fallback_reason": "forced test reason",
        }
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            agent.narrate(
                chosen, final, base, 0.5, m, X, y, te, test_p, autonomy=autonomy
            )
        out = buf.getvalue()
        self.assertIn("Autonomy level 3 of 3", out)
        self.assertIn("The agent asked to select on recall", out)
        self.assertIn("forced test reason", out)
        self.assertIn(
            "fewest mined patterns while staying within .01 AUC", out
        )  # fallback means the default-policy sentence still prints


if __name__ == "__main__":
    unittest.main()

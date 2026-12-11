import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

import agent


class DemoTests(unittest.TestCase):
    def test_split_and_data(self):
        X, y, _g, truth = agent.dataset()
        tr, va, te = agent.split(y, 42)
        self.assertEqual([len(tr), len(va), len(te)], [1440, 480, 480])
        self.assertEqual(len(set(np.r_[tr, va, te])), 2400)
        self.assertFalse(X.isna().any().any())
        self.assertIsNotNone(truth)
        self.assertNotIn("group", X)

    def test_static_policy(self):
        first, second, third = agent.CONFIG_ORDER[:3]
        self.assertEqual(
            agent.next_action([], list(agent.CONFIGS), "static", ""), first
        )
        self.assertEqual(
            agent.CONFIGS[first]["estimator"], "lr"
        )  # first try is always serializable
        self.assertEqual(
            agent.next_action([{"auc": 0.7}], [second, third], "static", ""), second
        )
        self.assertEqual(
            agent.next_action(
                [{"auc": 0.7}, {"auc": 0.7}], [third, "stop"], "static", ""
            ),
            third,
        )
        self.assertEqual(
            agent.next_action(
                [{"auc": 0.9}, {"auc": 0.7}], [third, "stop"], "static", ""
            ),
            "stop",
        )
        self.assertEqual(
            agent.next_action(
                [{"auc": 0.5}] * agent.MAX_EXPERIMENTS, [third, "stop"], "static", ""
            ),
            "stop",
        )

    def test_metrics_and_threshold(self):
        y = np.array([0, 0, 1, 1])
        p = np.array([0.1, 0.2, 0.3, 0.4])
        t = agent.threshold(y, p)
        self.assertEqual(agent.metrics(y, p, t)["accuracy"], 1)
        self.assertIsNone(agent.metrics(y[:2], p[:2])["auc"])

    def test_rule_guard(self):
        X = pd.DataFrame({"tenure": [0, 12, 72]})
        with self.assertRaises(ValueError):
            agent.check_labels(pd.DataFrame({"pattern": ["tenure=[0,5184]"]}), X)
        self.assertEqual(
            agent.check_labels(pd.DataFrame({"pattern": ["tenure=[0,72)"]}), X), 1
        )
        with self.assertRaises(ValueError):
            agent.check_labels(pd.DataFrame({"pattern": ["unsupported"]}), X)

    def test_ollama_invalid_and_unavailable(self):
        for raw in ['{"action":"deploy"}', "not json", '{"action":7}']:
            with (
                patch(
                    "agent.urllib.request.urlopen",
                    return_value=io.BytesIO(json.dumps({"response": raw}).encode()),
                ),
                self.assertRaises((ValueError, KeyError)),
            ):
                agent.ollama_choice("demo", [], ["compact"])
        with (
            patch("agent.urllib.request.urlopen", side_effect=TimeoutError),
            self.assertRaises(TimeoutError),
        ):
            agent.ollama_choice("demo", [], ["compact"])

    def test_all_static_and_repeatability(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "run"
            r = agent.run(path)
            self.assertEqual(r["approval"], "NOT APPROVED")
            self.assertGreater(r["test"]["auc"], 0.65)
            self.assertTrue(r["serialization_roundtrip"])
            self.assertGreater(r["rule_items_checked"], 0)
            self.assertEqual(sum(g["n"] for g in r["subgroups"].values()), 480)
            self.assertIsNotNone(r["causal"])
            self.assertLess(
                abs(r["causal"]["estimated_ate"] - r["causal"]["true_ate"]), 0.10
            )
            for name in [
                "report.md",
                "patterns.csv",
                "coefficients.csv",
                "model.hug",
                "audit/model_card.json",
                "audit/audit_manifest.json",
                "frozen_selection.json",
                "trace.json",
            ]:
                self.assertTrue((path / name).is_file(), name)
            repeat = agent.run(Path(d) / "run-repeat")
            self.assertEqual(r["selected"], repeat["selected"])
            self.assertEqual(r["test"], repeat["test"])
            self.assertEqual(r["causal"], repeat["causal"])
            self.assertEqual(
                (path / "patterns.csv").read_bytes(),
                (Path(d) / "run-repeat" / "patterns.csv").read_bytes(),
            )
            with self.assertRaises(FileExistsError):
                agent.run(path)

    def test_ollama_protocol_full_workflow(self):
        first, second = agent.CONFIG_ORDER[:2]
        actions = iter([second, first, "stop"])
        calls = []

        def fake(req, timeout):
            self.assertEqual(req.full_url, "http://127.0.0.1:11434/api/generate")
            payload = json.loads(req.data)
            schema = payload["format"]
            self.assertEqual(schema["required"], ["action"])
            self.assertFalse(schema["additionalProperties"])
            action = next(actions)
            self.assertIn(action, schema["properties"]["action"]["enum"])
            self.assertFalse(payload["stream"])
            self.assertNotIn("test_auc", payload["prompt"])
            calls.append(payload)
            return io.BytesIO(
                json.dumps({"response": json.dumps({"action": action})}).encode()
            )

        with (
            tempfile.TemporaryDirectory() as d,
            patch("agent.urllib.request.urlopen", side_effect=fake),
        ):
            path = Path(d) / "ollama"
            r = agent.run(path, "ollama", "mock-model")
            self.assertEqual(r["mode"], "ollama")
            self.assertEqual(len(calls), 3)
            self.assertEqual(
                [x["chosen"] for x in json.loads((path / "trace.json").read_text())],
                [second, first, "stop"],
            )
            self.assertEqual(len(r["validation"]), 2)

    def test_test_data_cannot_change_selection(self):
        # Hold split fixed, perturb only final-test labels and feature values.
        X, y, g, truth = agent.dataset()
        tr, va, te = agent.split(y, 42)
        X2 = X.copy()
        numeric = [c for c in X2.columns if c != "offer"]
        cols = [X2.columns.get_loc(c) for c in numeric]
        X2.iloc[te, cols] = 1 - X2.iloc[te, cols]
        X2.loc[te, "offer"] = np.where(X2.loc[te, "offer"] == "yes", "no", "yes")
        y2 = y.copy()
        y2[te] = 1 - y2[te]
        with tempfile.TemporaryDirectory() as d:
            first = agent.run(Path(d) / "first")
            with (
                patch("agent.dataset", return_value=(X2, y2, g, truth)),
                patch("agent.split", return_value=(tr, va, te)),
            ):
                second = agent.run(Path(d) / "second")
            self.assertEqual(first["validation"], second["validation"])
            self.assertEqual(first["selected"], second["selected"])
            self.assertNotEqual(first["test"], second["test"])


if __name__ == "__main__":
    unittest.main()

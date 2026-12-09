from __future__ import annotations

import importlib.util
import os
from pathlib import Path
import subprocess
import unittest
from unittest import mock

PROOF = Path(__file__).resolve().parents[1] / "proofs" / "pyterrier-008-algebra-interface" / "run.py"


def load():
    spec = importlib.util.spec_from_file_location("receipt", PROOF)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def completed(returncode=0, stdout="", stderr=""):
    return subprocess.CompletedProcess([], returncode, stdout, stderr)


class ReceiptTimeoutTests(unittest.TestCase):
    def test_receipt_budgets_are_declared_values_overridable(self) -> None:
        mod = load()
        seen = []

        def fake(*args, **kwargs):
            seen.append(kwargs["timeout"])
            return completed(0, "{}")

        env = {k: v for k, v in os.environ.items() if k not in ("ALGEBRA_PROOF_TIMEOUT_S", "FLEX_CLI_TIMEOUT_S")}
        with mock.patch.dict(os.environ, env, clear=True), mock.patch.object(mod.subprocess, "run", side_effect=fake):
            mod._run_score_proof()
            mod._cli_query("q")
            self.assertEqual(seen, [300.0, 120.0])
            os.environ["ALGEBRA_PROOF_TIMEOUT_S"] = "42"
            os.environ["FLEX_CLI_TIMEOUT_S"] = "7"
            mod._run_score_proof()
            mod._cli_query("q")
        self.assertEqual(seen[2:], [42.0, 7.0])



if __name__ == "__main__":
    unittest.main()

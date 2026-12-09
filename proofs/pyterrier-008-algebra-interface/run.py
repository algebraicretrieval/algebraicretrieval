#!/usr/bin/env python3
"""Installed-surface receipt layered over the public independent scorer proof."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile


ALGEBRA = Path(os.environ.get(
    "FLEX_ALGEBRA_ROOT", "/home/axp/.flex/modules/algebra"
))
FLEX_SOURCE = Path(os.environ.get(
    "FLEX_SOURCE_ROOT", "/home/axp/projects/flexsearch/main"
))
VASWANI = Path(os.environ.get(
    "VASWANI_DB",
    "/home/axp/projects/flex/flexsql/repo/materials/datasets/pyterrier/vaswani.db",
))
FLEX_CLI = Path(os.environ.get(
    "FLEX_CLI", "/home/axp/projects/flexsearch/main/venv/bin/flex"
))
PUBLIC_RUNNER = Path(os.environ.get(
    "ALGEBRA_PUBLIC_PROOF",
    "/home/axp/projects/algebraicretrieval/repo/proofs/pyterrier/run.py",
))


# Declared budgets in seconds; the environment overrides, 0 is unlimited.
DECLARED_SECONDS = {"ALGEBRA_PROOF_TIMEOUT_S": 300.0, "FLEX_CLI_TIMEOUT_S": 120.0}


def _declared_seconds(name):
    value = os.environ.get(name, "").strip()
    return (float(value) or None) if value else DECLARED_SECONDS[name]


def _bundle_hash(root: Path) -> tuple[str, dict[str, str]]:
    files = {}
    aggregate = hashlib.sha256()
    for path in sorted(root.glob("*.py")):
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        files[path.name] = digest
        aggregate.update(path.name.encode())
        aggregate.update(bytes.fromhex(digest))
    return aggregate.hexdigest(), files


def _run_score_proof():
    env = os.environ.copy()
    env["FLEX_ALGEBRA_ROOT"] = str(ALGEBRA)
    env["FLEX_SOURCE_ROOT"] = str(FLEX_SOURCE)
    env["VASWANI_DB"] = str(VASWANI)
    process = subprocess.run(
        [sys.executable, str(PUBLIC_RUNNER)],
        text=True,
        capture_output=True,
        env=env,
        timeout=_declared_seconds("ALGEBRA_PROOF_TIMEOUT_S"),
    )
    if process.returncode:
        raise RuntimeError(process.stderr.strip() or process.stdout.strip())
    return json.loads(process.stdout)


def _contract_mapping():
    return {
        "R": {
            "kind": "relation", "relation": "documents", "key": "docno",
            "columns": ["text"], "domain": "Vaswani documents",
        },
        "E": {
            "kind": "matrix", "relation": "embeddings", "key": "docno",
            "columns": ["vector"], "domain": "FLOAT32[128] row-normalized",
        },
        "q1": {
            "kind": "query", "relation": "query_vectors", "key": "qid",
            "value": "1", "columns": ["vector"], "domain": "FLOAT32[128] unit primitive",
            "expression": 'similar("q1")',
        },
        "q2": {
            "kind": "query", "relation": "embeddings", "key": "docno",
            "value": "2008", "columns": ["vector"], "domain": "FLOAT32[128] unit primitive",
            "expression": 'similar("q2")',
        },
        "m": {
            "kind": "mask", "relation": "pyterrier_bm25_results", "key": "docno",
            "selector": {"qid": "1"}, "domain": "BM25 support(qid=1): 52 ids",
            "expression": 'mask("m")',
        },
        "w": {
            "kind": "weight", "relation": "pyterrier_bm25_results", "key": "docno",
            "columns": ["score"], "selector": {"qid": "1"}, "normalize": "max",
            "domain": "BM25 score/max: total on m", "expression": 'weight("w")',
        },
    }


def _agent_query_path(db, mapping, expression):
    previous = {
        name: os.environ.get(name)
        for name in (
            "FLEX_HOME", "FLEX_MODULE_PATH", "FLEX_ALGEBRA", "FLEX_ALGEBRA_CONTRACT"
        )
    }
    try:
        with tempfile.TemporaryDirectory() as flex_home:
            os.environ["FLEX_HOME"] = flex_home
            os.environ["FLEX_MODULE_PATH"] = str(ALGEBRA.parent)
            os.environ["FLEX_ALGEBRA"] = "1"
            os.environ["FLEX_ALGEBRA_CONTRACT"] = json.dumps(mapping)
            sys.path.insert(0, str(FLEX_SOURCE))
            from flex.retrieve.execute import execute

            db.row_factory = sqlite3.Row
            orient = execute(db, "algebra('orient')")
            rows = execute(db, f"algebra('{expression}')")
    finally:
        for name, value in previous.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value
    if not isinstance(orient, list):
        raise RuntimeError(f"agent orient failed: {orient}")
    if not isinstance(rows, list):
        raise RuntimeError(f"agent query failed: {rows}")
    return orient, rows


def _cli_query(query: str):
    env = os.environ.copy()
    env["FLEX_ALGEBRA"] = "1"
    env.pop("FLEX_MODULE_PATH", None)
    process = subprocess.run(
        [str(FLEX_CLI), "search", "--cell", "chatgpt", "--json", query],
        text=True,
        capture_output=True,
        env=env,
        timeout=_declared_seconds("FLEX_CLI_TIMEOUT_S"),
    )
    if process.returncode:
        raise RuntimeError(process.stderr.strip() or process.stdout.strip())
    result = json.loads(process.stdout)
    if isinstance(result, dict) and result.get("error"):
        raise RuntimeError(result["error"])
    return result


def main():
    if not PUBLIC_RUNNER.exists():
        raise FileNotFoundError(PUBLIC_RUNNER)
    if not VASWANI.exists():
        raise FileNotFoundError(VASWANI)

    score_proof = _run_score_proof()
    score_proof_bytes = (json.dumps(score_proof, indent=2) + "\n").encode()
    score_proof_sha256 = hashlib.sha256(score_proof_bytes).hexdigest()
    bundle_digest, bundle_files = _bundle_hash(ALGEBRA)

    mapping = _contract_mapping()
    expression = "τ₁₀(m ▷ (w ⊙ (E @ q1)))"
    db = sqlite3.connect(f"file:{VASWANI}?mode=ro", uri=True)
    orient, agent_rows = _agent_query_path(db, mapping, expression)
    expected = {"E @ q", "m ▷ S", "w ⊙ S", "S₁ ⊕ S₂", "τₖ(S)"}
    oriented = {row["token"] for row in orient if row.get("status") == "ok"}
    expected_rows = score_proof["cases"]["mask_weight_composition"]["algebra"]
    agent_pairs = [(str(row["id"]), float(row["score"])) for row in agent_rows]
    proof_pairs = [(str(row["id"]), float(row["score"])) for row in expected_rows]

    embedded_orient = _cli_query("algebra('orient')")
    baseline = _cli_query("algebra('τ₅(E @ similar(algebraic retrieval))')")
    assigned = _cli_query(
        "algebra('q = similar(algebraic retrieval)\nτ₅(E @ q)')"
    )
    composed = _cli_query(
        "algebra('τ₅((E @ similar(algebra)) - 0.5·(E @ similar(retrieval)))')"
    )
    passed = (
        score_proof.get("passed") is True
        and score_proof["bundle"]["sha256"] == bundle_digest
        and expected <= oriented
        and agent_pairs == proof_pairs
        and baseline == assigned
        and len(composed) == 5
    )
    receipt = {
        "kind": "installed_surface",
        "score_proof": score_proof,
        "score_proof_sha256": score_proof_sha256,
        "installed_surface": {
            "contract_orient": orient,
            "agent_expression": expression,
            "agent_rows": agent_rows,
            "agent_matches_score_proof": agent_pairs == proof_pairs,
            "embedded_cell": "chatgpt",
            "embedded_orient": embedded_orient,
            "named_assignment_matches": baseline == assigned,
            "composed_query_rows": composed,
        },
        "installed_bundle": {
            "root": str(ALGEBRA),
            "sha256": bundle_digest,
            "files": bundle_files,
        },
        "envelope_note": (
            "This installed receipt intentionally differs from the public receipt: "
            "it embeds the public score proof plus absolute installation paths, contract orient, "
            "agent-transport rows, and embedded-cell smoke evidence. Bundle and score-proof "
            "digests are the cross-envelope integrity checks."
        ),
        "passed": passed,
    }
    print(json.dumps(receipt, indent=2))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())

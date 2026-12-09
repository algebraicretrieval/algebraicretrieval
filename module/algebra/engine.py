"""Phase 0 keystone — the scoring primitive every later phase needs.

Reach the embedder and the cell's normalized embedding matrix `E` from outside
the vec_ops closure, compose an ARBITRARY query vector `q`, and score `E @ q`.

On a serving host the planner scores in SQL through flex's Store; this file gives
the NumPy runtime its query embedder, and its matrix only on a connection without sqlite-vec.
A single normalized primitive therefore produces the same cosine ranking. A
linear composition retains its magnitude and is scored by raw inner product;
that is the score-preserving semantics vec_ops's always-normalized query path
cannot provide.
"""

from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from score_semantics import compose_query, normalize_primitive, score_inner_product, stable_top_indices

_QUERY_PREFIX = "search_query: "   # must match register_vec_ops's embed_query lambda


_db_cache: dict = {}   # db file path -> (E, ids), built once per process


def cell_engine_from_db(db):
    """(embed_fn, E, ids) from a LIVE connection — for use inside a materializer,
    which gets `db` but not a cell name. Builds E from `_raw_chunks` blobs once,
    memoized per db path (first call ~1-2s on a large cell, then free)."""
    path = None
    for row in db.execute("PRAGMA database_list").fetchall():
        if row[1] == "main":
            path = row[2]
            break

    # Only a connection without sqlite-vec comes here (standalone research use):
    # on a serving host the planner scores in SQL through flex's Store and holds
    # no matrix. The cell's own embeddings are read once, at serving width.
    if path and path in _db_cache:
        E, ids = _db_cache[path]
    else:
        from flex.retrieve.embeddings import _serve_dim
        serve_dim = int(_serve_dim(db) or 128)
        ids, rows = [], []
        for identity, blob in db.execute(
                "SELECT id, embedding FROM _raw_chunks WHERE embedding IS NOT NULL AND length(embedding) >= ?",
                (4 * serve_dim,)):
            ids.append(identity)
            rows.append(np.frombuffer(blob, dtype=np.float32, count=serve_dim))
        if not ids:
            raise RuntimeError("no embeddings in this cell (algebra engine needs an embedded cell)")
        E = np.stack(rows).astype(np.float32)
        E /= np.clip(np.linalg.norm(E, axis=1, keepdims=True), 1e-12, None)
        if path:
            _db_cache[path] = (E, ids)

    from flex.engine import _query_embedder_for
    from flex.retrieve.embeddings import _serve_dim, active_model

    embed_query, _ = _query_embedder_for(
        active_model(db), int(_serve_dim(db) or E.shape[1])
    )

    def embed_fn(text: str) -> np.ndarray:
        return normalize_primitive(embed_query(text))

    return embed_fn, E, ids


def query_embedder(db):
    """The cell's query embedder alone (unit vectors at its serving width); no matrix."""
    from flex.engine import _query_embedder_for
    from flex.retrieve.embeddings import _serve_dim, active_model

    embed_query, _ = _query_embedder_for(active_model(db), int(_serve_dim(db) or 256))

    def embed_fn(text: str) -> np.ndarray:
        return normalize_primitive(embed_query(text))

    return embed_fn


def compose(terms, embed_fn) -> np.ndarray:
    """Compose normalized primitives without renormalizing their signed sum."""
    return compose_query((float(coef), embed_fn(text)) for coef, text in terms)


def _align(q: np.ndarray, d: int) -> np.ndarray:
    """Require the query vector and matrix to inhabit exactly the same space."""
    if q.shape[0] != d:
        raise ValueError(
            f"query vector dimension mismatch: q={q.shape[0]}, E={d}; "
            "refusing implicit truncation"
        )
    return q


def score(E: np.ndarray, ids, q: np.ndarray, top: int = 10, mask_ids=None):
    """Raw inner-product E @ q, top-N. Unit primitive q is cosine-equivalent."""
    q = _align(q, E.shape[1])
    s = score_inner_product(E, q)
    if mask_ids is not None:
        keep = np.fromiter((i for i, _id in enumerate(ids) if _id in mask_ids),
                           dtype=np.int64)
        if keep.size == 0:
            return []
        local = stable_top_indices([ids[int(i)] for i in keep], s[keep], top)
        order = keep[local]
    else:
        order = stable_top_indices(ids, s, top)
    return [(ids[int(i)], float(s[int(i)])) for i in order]

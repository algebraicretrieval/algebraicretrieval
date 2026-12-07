"""Scores from SQL on sqlite-vec over the serving store, for the planner.

When the query connection carries sqlite-vec and the serving store attached as
`serving` (the engine sets both up before the authorizer engages), the planner
computes every similarity score with the same compiled statement flexSQL runs
(lower_sql.py). Operators over a result set (MMR, dedup, surprise, time order)
read only their candidates' vectors and timestamps from SQL. Nothing here holds
a matrix.
"""

from __future__ import annotations

import dataclasses
import os
import struct
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ir import Mask, ScoreExpr, Top  # noqa: E402
import lower_sql  # noqa: E402

SCHEMA = "serving"
_CHUNK = 900


def _main_tables(db) -> set[str]:
    return {r[0] for r in db.execute("SELECT name FROM main.sqlite_schema")}


def _table_for(db) -> str | None:
    """The serving table for this connection's main database, from the store's _meta."""
    path = next((r[2] for r in db.execute("PRAGMA database_list") if r[1] == "main"), None)
    if not path:
        return None
    rows = db.execute(f"SELECT key FROM {SCHEMA}._meta WHERE key LIKE '%:source' AND value = ?",
                      (os.path.abspath(path),)).fetchall()
    return rows[0][0].rsplit(":", 1)[0] if rows else None


class StoreRuntime:
    def __init__(self, db, table: str, embed_fn):
        self.db, self.table, self.embed_fn = db, table, embed_fn
        names = {r[0] for r in db.execute(f"SELECT name FROM {SCHEMA}.sqlite_schema")}
        t = table
        self.vectors_rel = f'{SCHEMA}."{t}"'
        id_cols = {r[1] for r in db.execute(f'PRAGMA {SCHEMA}.table_info("{t}_ids")')}
        has_rid = "rid" in id_cols
        self.tables = _main_tables(db)
        self.parts = {
            "codes": (f'{SCHEMA}."{t}_ids"', f'{SCHEMA}."{t}_i8"') if {f"{t}_ids", f"{t}_i8"} <= names else None,
            "windows": f'{SCHEMA}."{t}_win"' if f"{t}_win" in names else None,
            "times": f'{SCHEMA}."{t}_ids"' if "ts" in id_cols else None,
            "fresh": ((f'{SCHEMA}."{t}_ids"', f"SELECT CAST(value AS INTEGER) FROM {SCHEMA}._meta WHERE key = '{t}:generation'")
                      if has_rid and "_vector_changes" in self.tables else None),
        }

    @classmethod
    def open(cls, db, embed_fn):
        """A runtime when the connection carries sqlite-vec: over the store's table
        for this database when it has one, else over the database's own embeddings."""
        try:
            db.execute("SELECT vec_version()").fetchone()
        except Exception:
            return None
        table = None
        try:
            if any(r[1] == SCHEMA for r in db.execute("PRAGMA database_list")):
                table = _table_for(db)
        except Exception:
            table = None
        if table:
            return cls(db, table, embed_fn)
        if "_raw_chunks" not in _main_tables(db):
            return None
        return cls.own(db, embed_fn)

    @classmethod
    def own(cls, db, embed_fn):
        """Scores from the database's own _raw_chunks embeddings, sliced and normalised per row."""
        self = cls.__new__(cls)
        self.db, self.table, self.embed_fn = db, None, embed_fn
        self.tables = _main_tables(db)
        d = int(np.asarray(embed_fn("dimension probe")).shape[-1])
        self.vectors_rel = (f"(SELECT id, vec_normalize(vec_slice(embedding, 0, {d})) AS v FROM main._raw_chunks "
                            f"WHERE embedding IS NOT NULL AND length(embedding) >= {4 * d})")
        self.parts = {"codes": None, "fresh": None, "times": None,
                      "windows": (f"(SELECT chunk_id AS id, window_index AS w, vec_normalize(vec_slice(embedding, 0, {d})) AS v "
                                  f"FROM main._raw_chunk_windows WHERE length(embedding) >= {4 * d})"
                                  if "_raw_chunk_windows" in self.tables else None)}
        return self

    # -- statements --------------------------------------------------------

    def _query_sql(self, text: str) -> str:
        v = np.asarray(self.embed_fn(text), dtype=np.float32)
        return f"vec_normalize(vec_f32(X'{v.tobytes().hex()}'))"

    def top(self, top: Top) -> list[tuple[str, float]]:
        sql = lower_sql.compile_top(top, vectors=self.vectors_rel, tables=self.tables,
                                    codes=self.parts["codes"], windows=self.parts["windows"],
                                    fresh=self.parts["fresh"], query_sql=self._query_sql,
                                    times=self.parts["times"])
        return [(r[1], float(r[2])) for r in self.db.execute(sql)]

    def score_ids(self, expr: ScoreExpr, ids: list[str]) -> list[tuple[str, float]]:
        """Every id in ids scored by expr's query terms (rescore)."""
        if not ids:
            return []
        bare = ScoreExpr(terms=expr.terms, mask=Mask([("ids", list(ids))]))
        return self.top(Top(len(ids), bare))

    # -- candidate data ------------------------------------------------------

    def vectors(self, ids: list[str]) -> dict[str, np.ndarray]:
        """Current pooled unit vectors of ids (rows newer than the store first)."""
        low = lower_sql.Lowering(self.vectors_rel, self.tables, fresh=self.parts["fresh"])
        prelude = ("WITH " + ", ".join(low.prelude) + " ") if low.prelude else ""
        out: dict[str, np.ndarray] = {}
        for start in range(0, len(ids), _CHUNK):
            part = list(ids[start:start + _CHUNK])
            values = ",".join(f"({lower_sql.literal(i)})" for i in part)
            sql = (f"{prelude}SELECT i.column1, {low.vector_of('i.column1')} FROM (VALUES {values}) AS i")
            for identity, blob in self.db.execute(sql):
                if blob is not None:
                    out[identity] = np.frombuffer(blob, dtype=np.float32)
        return out

    def has(self, ids: list[str]) -> set[str]:
        return set(self.vectors(list(ids)))

    def timestamps(self, ids: list[str]) -> dict[str, float]:
        out: dict[str, float] = {}
        for start in range(0, len(ids), _CHUNK):
            part = list(ids[start:start + _CHUNK])
            marks = ",".join("?" for _ in part)
            for identity, ts in self.db.execute(
                    f"SELECT id, timestamp FROM _raw_chunks WHERE id IN ({marks})", part):
                out[identity] = float(ts or 0)
        return out


def without_barriers(expr: ScoreExpr) -> tuple[ScoreExpr, list]:
    """expr minus its diverse/dedup selectors (run after the statement), and those selectors."""
    after = [s for s in expr.selectors if s.kind in ("diverse", "dedup")]
    keep = [s for s in expr.selectors if s.kind not in ("diverse", "dedup")]
    return dataclasses.replace(expr, selectors=keep), after

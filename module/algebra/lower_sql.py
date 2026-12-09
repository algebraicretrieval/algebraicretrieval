"""Lower an Algebraic Retrieval program to one SQL statement on sqlite-vec.

The program is parsed by ``parse.py`` into the IR in ``ir.py``; both files are
the ones the NumPy runtime uses (github.com/algebraicretrieval/algebraicretrieval,
module/algebra). This module is the second backend for that IR: it emits SQL and
runs nothing. The launcher runs the SQL like any other statement.

Score contract (the reference scorer's, score_semantics.py):

    E rows                unit-length float32
    primitive queries     unit-length, each normalized on its own
    composed query        not normalized: score = sum(coef_i * (E . q_i))
    selection             score DESC, id ASC

On unit vectors E . q = 1 - d*d/2 for the L2 distance d, which is the form
sqlite-vec computes fastest. `vectors` names a relation of (id, v) holding
unit-length vectors at the serving width.

Rows in hidden sessions (a source with no visible row in
_coding_agent_source_visibility) are never scored, as on the engine's path.

A chunk embedded in more than one window scores each query term by its best
window, as the engine scores a plain query; a chunk without windows uses its
pooled vector. Rows embedded since the store's generation are read from the
source and replace their stale store rows, so a statement sees every embedded
row and no deleted one.

A plain nearest-neighbour program (one unbent query term, no mask, no weight,
no selector) over a source that has int8 codes beside its vectors reads the
codes first: it scores a small pool exactly to learn the k-th distance, then
scores exactly every row whose code could still be that close (a code's
distance is within 16/255 of the true distance for the row and for the
query). The result equals the full scan.

An operator this backend has no SQL form for is refused by name; nothing is
approximated.
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ir import Fuse, Keyword, Mask, Op, Rescore, Restrict, ScoreExpr, Top  # noqa: E402
from parse import ParseError, parse  # noqa: E402

# Scoring is flex's: the module writes every score through flex's Store, which
# knows the serving store (rows embedded since its generation, windows, hidden
# sessions, int8 codes). The host puts the flex engine on the path.
from flex.retrieve.store_sql import DIMENSIONS, Store, literal  # noqa: E402

QUERY_PREFIX = "search_query: "


class Unsupported(ValueError):
    """The program is valid algebra that this backend cannot express in SQL."""


class Lowering(Store):
    """The algebra's compiler: parsing, the IR, masks and refusals, over flex's Store."""

    def __init__(self, vectors: str, tables: set[str], chunks: str = "_raw_chunks",
                 codes: tuple[str, str] | None = None, windows: str | None = None,
                 fresh: tuple[str, str] | None = None, query_sql=None, times: str | None = None):
        super().__init__(vectors, tables, chunks, codes=codes, windows=windows, fresh=fresh,
                         times=times, prefix="alg")
        self.query_sql = query_sql  # text -> SQL for a unit query vector, or None to embed in SQL

    # -- masks ---------------------------------------------------------------

    def id_set(self, p) -> str | None:
        """A predicate an index answers as a set of ids, or None."""
        kind = p[0]
        if kind == "type" and "_types_message" in self.tables:
            if str(p[1]) == "file":
                return "SELECT chunk_id AS id FROM _types_file_body"
            return f"SELECT chunk_id AS id FROM _types_message WHERE type={literal(p[1])}"
        if kind == "community":
            return ("SELECT es.chunk_id AS id FROM _edges_source es "
                    "JOIN _enrich_source_graph g ON es.source_id=g.source_id "
                    f"WHERE g.community_id={int(p[1])}")
        if kind == "hub":
            return ("SELECT es.chunk_id AS id FROM _edges_source es "
                    "JOIN _enrich_source_graph g ON es.source_id=g.source_id WHERE g.is_hub=1")
        if kind == "ids":
            values = ",".join(f"({literal(i)})" for i in p[1]) or "(NULL)"
            return f"SELECT column1 AS id FROM (VALUES {values})"
        if kind == "repo":
            pattern = literal("%" + str(p[1]) + "%")
            return f"SELECT chunk_id AS id FROM _edges_repo_identity WHERE repo_root LIKE {pattern}"
        return None

    def row_test(self, p) -> tuple[str, str]:
        """A predicate tested row by row: (relation it reads, condition on alias r)."""
        kind = p[0]
        if kind == "recent":
            return self.chunks, f"r.timestamp >= unixepoch('now','-{int(p[1])} days')"
        if kind == "minlen":
            return self.chunks, f"length(r.content) >= {int(p[1])}"
        if kind == "type":
            return "chunks", f"r.type = {literal(p[1])}"
        if kind == "eq":
            column = str(p[1])
            if not column.isidentifier():
                raise Unsupported(f"eq: unsafe column name {column!r}")
            return "chunks", f"r.{column} = {literal(p[2])}"
        if kind == "raw":
            return "chunks", f"({p[1]})"
        if kind == "contract":
            raise Unsupported("mask(name) from a contract has no SQL form here; write the predicate with raw(...)")
        raise Unsupported(f"unknown mask predicate {kind!r}")

    def mask(self, mask: Mask | None) -> str | None:
        """The mask as `SELECT id ...`. Indexed id sets are intersected first, and
        row tests then read only the rows that survive them."""
        if mask is None or not mask.preds:
            return None
        sets = [s for s in (self.id_set(p) for p in mask.preds) if s is not None]
        tests = [self.row_test(p) for p in mask.preds if self.id_set(p) is None]
        current = " INTERSECT ".join(f"SELECT id FROM ({s})" for s in sets) if sets else None
        for relation in dict.fromkeys(relation for relation, _ in tests):
            condition = " AND ".join(c for rel, c in tests if rel == relation)
            if current is None:
                current = f"SELECT r.id AS id FROM {relation} AS r WHERE {condition}"
            else:
                current = (f"SELECT r.id AS id FROM ({current}) AS b "
                           f"JOIN {relation} AS r ON r.id = b.id WHERE {condition}")
        return current

    # -- query vectors -------------------------------------------------------

    def centroid(self, arg) -> str:
        if isinstance(arg, Top):
            ids = f"SELECT id FROM ({self.top(arg)})"
        elif isinstance(arg, Mask):
            ids = self.mask(arg) or f"SELECT id FROM {self.vectors}"
        elif isinstance(arg, list):
            if not arg:
                raise Unsupported("centroid() needs at least one id")
            ids = "SELECT column1 AS id FROM (VALUES " + ",".join(f"({literal(i)})" for i in arg) + ")"
        else:
            raise Unsupported("centroid(prev) is only valid inside a sequence, which this backend does not run")
        return super().centroid(ids)

    def primitive(self, term) -> str:
        if term.kind == "similar":
            if self.query_sql is not None:
                return self.query_sql(str(term.arg))
            text = literal(QUERY_PREFIX + str(term.arg))
            return f"vec_normalize(vec_slice(llm_embed_generate({text}), 0, {DIMENSIONS}))"
        if term.kind == "centroid":
            return self.centroid(term.arg)
        raise Unsupported(f"unknown query term {term.kind}()")

    # -- scored relations ----------------------------------------------------

    def score(self, expr: ScoreExpr) -> tuple[list[str], str]:
        """CTEs for one score expression, and the name of the last one (id, score)."""
        terms = [(float(st.coef) * float(qt.coef), qt) for st in expr.terms for qt in st.q]
        if not terms:
            raise Unsupported("a score expression needs at least one query")
        vectors = [(coef, lambda qt=qt: self.primitive(qt)) for coef, qt in terms]
        ctes, last = self.scored(vectors, self.mask(expr.mask))
        return self.post(ctes, last, expr.weights, expr.selectors)

    def post(self, ctes: list[str], last: str, weights, selectors) -> tuple[list[str], str]:
        for weight in weights:
            if weight.kind != "decay":
                raise Unsupported(f"weight {weight.kind}() has no SQL form on this backend")
            w = self.name("w")
            days = max(1, int(weight.arg))
            if self.times:
                # The store keeps each row's timestamp beside it; a row newer than the
                # store takes the source's.
                stamp = (f"CASE WHEN r.id IN (SELECT id FROM {self.stale}) THEN "
                         f"(SELECT s.timestamp FROM {self.chunks} AS s WHERE s.id = r.id) ELSE c.ts END"
                         if self.fresh else "c.ts")
                join = f"LEFT JOIN {self.times} AS c ON c.id = r.id"
            else:
                stamp, join = "c.timestamp", f"LEFT JOIN {self.chunks} AS c ON c.id = r.id"
            ctes.append(
                f"{w} AS (SELECT r.id AS id, CASE WHEN ({stamp}) > 0 THEN r.score * "
                f"pow(0.5, max(0.0, (unixepoch() - ({stamp})) / 86400.0) / {days}) ELSE r.score END AS score "
                f"FROM {last} AS r {join})"
            )
            last = w
        for selector in selectors:
            if selector.kind != "threshold":
                raise Unsupported(
                    f"{selector.kind}() is iterative selection and has no SQL form; "
                    "run the program without it and select with -post 'mmr lambda=… k=…'"
                )
            t = self.name("t")
            ctes.append(f"{t} AS (SELECT id, score FROM {last} WHERE score >= {float(selector.arg)!r})")
            last = t
        return ctes, last

    def relation(self, node) -> tuple[list[str], str]:
        if isinstance(node, ScoreExpr):
            return self.score(node)
        kind = {Keyword: "kw()", Fuse: "⊕ / rrf()", Rescore: "rescore()", Restrict: "▷ over a transformed relation"}.get(type(node))
        if isinstance(node, Op):
            kind = f"{node.kind}()"
        raise Unsupported(f"{kind or type(node).__name__} has no SQL form on this backend yet")

    def plain(self, top: Top):
        """The single query term of a plain nearest-neighbour program, or None."""
        expr = top.expr
        if top.by != "score" or not self.codes or not isinstance(expr, ScoreExpr):
            return None
        if expr.mask is not None and expr.mask.preds:
            return None
        if expr.weights or expr.selectors:
            return None
        terms = [(float(st.coef) * float(qt.coef), qt) for st in expr.terms for qt in st.q]
        if len(terms) != 1 or terms[0][0] <= 0:
            return None
        return terms[0]

    def top(self, top: Top) -> str:
        """One SELECT of (ord, id, score) for a selection over a relation."""
        n = int(top.n)
        plain = self.plain(top)
        if plain is not None:
            return self.coded(plain[0], lambda: self.primitive(plain[1]), n)
        ctes, last = self.relation(top.expr)
        if top.by == "score":
            body = (f"SELECT row_number() OVER (ORDER BY score DESC, id ASC) AS ord, id, score "
                    f"FROM (SELECT id, score FROM {last} ORDER BY score DESC, id ASC LIMIT {n})")
        else:
            direction = "ASC" if top.by == "time:asc" else "DESC"
            pool = max(n * 40, 500)
            body = (
                f"SELECT row_number() OVER (ORDER BY c.timestamp {direction}, p.id ASC) AS ord, p.id AS id, p.score AS score "
                f"FROM (SELECT id, score FROM {last} ORDER BY score DESC, id ASC LIMIT {pool}) AS p "
                f"JOIN {self.chunks} AS c ON c.id = p.id WHERE c.timestamp > 0 "
                f"ORDER BY c.timestamp {direction}, p.id ASC LIMIT {n}"
            )
        return "WITH " + ", ".join(self.prelude + ctes) + " " + body


def compile_top(top: Top, *, vectors: str, tables: set[str], chunks: str = "_raw_chunks",
                codes=None, windows=None, fresh=None, query_sql=None, times=None) -> str:
    """The SQL for an already parsed selection: a SELECT of (ord, id, score)."""
    return Lowering(vectors, tables, chunks, codes, windows, fresh, query_sql, times).top(top)


def compile_program(program: str, *, vectors: str, tables: set[str], chunks: str = "_raw_chunks",
                    codes: tuple[str, str] | None = None, windows: str | None = None,
                    fresh: tuple[str, str] | None = None, times: str | None = None) -> str:
    """The SQL for one program: a SELECT of (ord, id, score)."""
    try:
        tree = parse(program)
    except ParseError as error:
        raise ValueError(f"algebra: {error}") from error
    return Lowering(vectors, tables, chunks, codes, windows, fresh, times=times).top(tree)


OPERATORS = [
    ("score", "similar(text)", "sql", "unit query vector from text, embedded in the statement"),
    ("score", "centroid(id, …) | centroid(top(…)) | centroid(<mask>)", "sql", "unit mean of the selected rows' vectors"),
    ("arithmetic", "a + b, a - b, k * a", "sql", "linear score arithmetic before selection; suppression is subtraction"),
    ("mask", "type(x), minlen(n), recent(days), repo(x), community(n), hub(), eq(column, value), raw(predicate)", "sql", "m ▷ S restricts support before scoring; & joins masks"),
    ("weight", "decay(days)", "sql", "w ⊙ S multiplies by 0.5^(age/days)"),
    ("select", "top(k, S), earliest(k, S), latest(k, S), threshold(t)", "sql", "score DESC, id ASC; earliest/latest reorder the relevance pool by source time"),
    ("score", "kw(text)", "engine only", "BM25 branch; join chunks_fts MATCH in SQL around the form instead"),
    ("fuse", "S ⊕ S, rrf(…), rescore(q, S)", "engine only", "no SQL form on this backend yet"),
    ("transform", "expand, window, coedited, same_repo, surprise", "engine only", "no SQL form on this backend yet"),
    ("select", "diverse, dedup", "engine only", "iterative selection; use -post 'mmr lambda=… k=…' after the statement"),
]


def orient_sql(vectors: str, note: str) -> str:
    rows = ",\n".join(
        f"({literal(role)}, {literal(form)}, {literal(status)}, {literal(meaning)})"
        for role, form, status, meaning in OPERATORS
    )
    return (
        "SELECT column1 AS role, column2 AS form, column3 AS backend, column4 AS meaning FROM (VALUES\n"
        f"{rows},\n({literal('vectors')}, {literal(vectors)}, 'sql', {literal(note)}))"
    )

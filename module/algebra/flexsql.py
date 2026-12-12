"""The algebra module's flexSQL launcher extension.

The flexSQL launcher loads this file when a statement matches PATTERN and calls
expand(sql, context): each algebra('<program>') is compiled to SQL by this
module's compiler, which writes every score through flex's Store, and runs like
any other statement. A form that is the whole statement returns ordered records
with their source time and content; inside SQL a form is a relation of
(id, score). algebra('orient') lists the operators; algebra('explain <program>')
returns the compiled SQL.

The context carries what the launcher knows: the target, its registered name
and file, the call's scope, the registry rows, the pinned shell's schema reader
and column check, and SQL quoting. Settings:

    FLEXSQL_ALGEBRA_VECTORS  the derived vector database (default v256)
    FLEXSQL_ALGEBRA_CODES    "0" scans full vectors instead of reading int8 codes;
                             the two return the same rows
"""

from __future__ import annotations

import os
import re
import sys
from pathlib import Path

PATTERN = r"\balgebra\s*\("
CALL = re.compile(r"\balgebra\s*\(\s*'((?:[^']|'')*)'\s*\)", re.IGNORECASE)
VECTORS = os.environ.get("FLEXSQL_ALGEBRA_VECTORS", "v256")
CODES = os.environ.get("FLEXSQL_ALGEBRA_CODES", "1") != "0"
HERE = Path(__file__).resolve().parent


def _store_parts(schema: str, table: str, has_codes: bool, has_windows: bool, has_rid: bool, has_ts: bool = False) -> dict:
    """What the store keeps beside a table: codes, windows, and the rowid map
    that lets a statement read rows embedded since the store's generation."""
    ids = f'{schema}."{table}_ids"'
    since = f"SELECT CAST(value AS INTEGER) FROM {schema}._meta WHERE key = '{table}:generation'"
    return {
        "codes": (ids, f'{schema}."{table}_i8"') if has_codes else None,
        "windows": f'{schema}."{table}_win"' if has_windows else None,
        "fresh": (ids, since) if has_rid else None,
        "times": ids if has_ts else None,
    }


def _vectors(context):
    """Where the target's unit-length serving vectors are: (relation, note, attach arguments, store parts).

    The derived vector database holds one table per embedded source. A database
    without a table there is scored from its own stored embeddings.
    """
    own = context.schema_names(Path(context.database)) if context.database is not None and str(context.database) != ":memory:" else set()
    if {"_srv", "_srv_ids", "_srv_i8", "_srv_meta"} <= own:
        # The database keeps its own serving tables: nothing outside it is read, scoped or not.
        ids = 'main."_srv_ids"'
        return 'main."_srv"', "vectors inside the database", [], {
            "codes": (ids, 'main."_srv_i8"') if CODES else None,
            "windows": 'main."_srv_win"' if "_srv_win" in own else None,
            "fresh": (ids, "SELECT CAST(value AS INTEGER) FROM main._srv_meta WHERE key = '_srv:generation'"),
            "times": ids,
        }
    table = (context.name or "").replace("-", "_")
    derived = next(
        (Path(path) for name, path, active in context.registry_rows()
         if name == VECTORS and active and Path(path).is_file()),
        None,
    )
    names = context.schema_names(derived) if derived is not None else set()
    if derived is not None and table and table in names:
        relation = f'"{table}"'
        has_codes = CODES and f"{table}_ids" in names and f"{table}_i8" in names
        has_windows = f"{table}_win" in names
        has_rid = f"{table}_ids" in names and context.has_column(derived, f"{table}_ids", "rid")
        has_ts = f"{table}_ids" in names and context.has_column(derived, f"{table}_ids", "ts")
        if context.scope is not None:
            if VECTORS not in context.scope:
                raise RuntimeError(
                    f"algebra() reads this database's vectors from '{VECTORS}', "
                    "which is outside this call's scope"
                )
            schema = f'"{VECTORS}"'
            return f"{schema}.{relation}", f"derived vectors in {VECTORS}", [], \
                _store_parts(schema, table, has_codes, has_windows, has_rid, has_ts)
        uri = derived.resolve().as_uri() + "?mode=ro"
        return (
            f"algebra_vectors.{relation}",
            f"derived vectors in {VECTORS}",
            ["-cmd", f"ATTACH {context.literal(uri)} AS algebra_vectors;"],
            _store_parts("algebra_vectors", table, has_codes, has_windows, has_rid, has_ts),
        )
    return (
        "(SELECT id, vec_normalize(vec_slice(embedding, 0, 256)) AS v FROM _raw_chunks "
        "WHERE embedding IS NOT NULL)",
        "stored embeddings, sliced and normalized per row",
        [],
        {"codes": None, "windows": None, "fresh": None, "times": None},
    )


def expand(sql: str, context) -> tuple[str, list[str]]:
    """Replace each algebra('<program>') with the SQL it compiles to."""
    if not CALL.search(sql):
        return sql, []
    if context.kind == "setup" or context.database is None or str(context.database) == ":memory:":
        raise RuntimeError("algebra() runs on a database; name the database, not a setup alias")
    if str(HERE) not in sys.path:
        sys.path.insert(0, str(HERE))
    from lower_sql import compile_program, orient_sql  # noqa: PLC0415

    vectors, note, attach, parts = _vectors(context)
    tables = context.schema_names(Path(context.database))

    def compiled(program: str) -> str:
        try:
            fresh = parts["fresh"] if "_vector_changes" in tables else None
            return compile_program(program, vectors=vectors, tables=tables, codes=parts["codes"],
                                   windows=parts["windows"], fresh=fresh, times=parts["times"])
        except ValueError as error:
            raise RuntimeError(str(error) if str(error).startswith("algebra") else f"algebra: {error}") from error

    whole = CALL.fullmatch(sql.strip().rstrip(";").strip())
    if whole:
        program = whole.group(1).replace("''", "'").strip()
        if program.lower() == "orient":
            return orient_sql(vectors, note) + ";", attach
        if program.lower().startswith("explain "):
            return f"SELECT {context.literal(compiled(program[8:]))} AS sql;", attach
        return (
            "SELECT r.id, r.score, datetime(c.timestamp, 'unixepoch') AS source_time, c.content "
            f"FROM ({compiled(program)}) AS r LEFT JOIN _raw_chunks AS c ON c.id = r.id ORDER BY r.ord;",
            attach,
        )
    return (
        CALL.sub(
            lambda match: "(SELECT id, score FROM (" + compiled(match.group(1).replace("''", "'")) + "))",
            sql,
        ),
        attach,
    )

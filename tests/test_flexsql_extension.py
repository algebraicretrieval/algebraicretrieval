from __future__ import annotations

import json
import os
from pathlib import Path
import sqlite3
import struct
import subprocess
import sys
import tempfile
import unittest

# The module's flexSQL launcher extension, run through the real launcher: the
# flex engine (with flexSQL in its flexsql/ folder) is found at FLEX_ENGINE.
MODULE = Path(__file__).resolve().parents[1] / "module" / "algebra"
ENGINE = Path(os.environ.get("FLEX_ENGINE", "/home/axp/projects/flexsearch/main"))
ROOT = ENGINE / "flexsql"
FLEXSQL = ROOT / "sqlite3"
PINNED_SQLITE = "/home/axp/.local/share/flex-sqlite-3.53.4/sqlite3"
EXTENSIONS = Path(os.environ.get("FLEXSQL_TEST_EXTENSIONS", str(ROOT / "extensions")))

sys.path.insert(0, str(ENGINE))
sys.path.insert(0, str(MODULE))
from lower_sql import Unsupported, compile_program  # noqa: E402

DIMENSIONS = 256


def unit(*hot: int) -> bytes:
    """A unit-length vector with equal weight on the given axes."""
    value = len(hot) ** -0.5
    return struct.pack(f"{DIMENSIONS}f", *[value if i in hot else 0.0 for i in range(DIMENSIONS)])


# id, type, timestamp, vector, content
ROWS = [
    ("a", "user_prompt", 1000, unit(0), "alpha"),
    ("b", "user_prompt", 3000, unit(0, 1), "bravo, the long one"),
    ("c", "assistant", 2000, unit(1), "charlie"),
    ("d", "user_prompt", 0, unit(2), "delta"),
]


class CompileTests(unittest.TestCase):
    def sql(self, program: str) -> str:
        return compile_program(program, vectors="v", tables={"_raw_chunks", "_types_message"})

    def test_selection_is_score_then_id(self) -> None:
        self.assertIn("ORDER BY score DESC, id ASC LIMIT 7", self.sql("top(7, similar(x))"))

    def test_question_is_embedded_in_the_statement_with_its_prefix(self) -> None:
        self.assertIn("llm_embed_generate('search_query: it''s here')", self.sql("top(1, similar(it's here))"))

    def test_suppression_is_one_scan_with_two_distances(self) -> None:
        sql = self.sql("top(5, similar(x) - 0.5*similar(y))")
        self.assertEqual(sql.count("FROM v AS x"), 1)
        self.assertIn("(1.0) * (1 - d0 * d0 / 2) + (-0.5) * (1 - d1 * d1 / 2)", sql)

    def test_indexed_mask_precedes_row_tests(self) -> None:
        sql = self.sql("top(5, (minlen(10) & type(user_prompt)) ▷ similar(x))")
        self.assertLess(sql.index("_types_message"), sql.index("length(r.content) >= 10"))

    def test_operators_without_a_sql_form_are_refused_by_name(self) -> None:
        for program, name in [
            ("top(5, kw(x) ⊕ similar(x))", "rrf"),
            ("top(5, expand(similar(x)))", "expand()"),
            ("top(5, diverse(0.7, similar(x)))", "diverse()"),
        ]:
            with self.assertRaises(Unsupported) as raised:
                self.sql(program)
            self.assertIn(name, str(raised.exception))

    def test_a_mask_is_never_a_weight(self) -> None:
        with self.assertRaises(ValueError):
            self.sql("top(5, type(user_prompt) * similar(x))")


@unittest.skipUnless((EXTENSIONS / "vec0.so").is_file(), "needs the pinned sqlite-vec extension")
class LauncherTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.flex_home = self.root / "flex-home"
        (self.flex_home / "modules").mkdir(parents=True)
        (self.flex_home / "modules" / "algebra").symlink_to(MODULE)
        self.registry = self.root / "registry.db"
        self.target = self.root / "target.db"
        self.derived = self.root / "v256.db"
        with sqlite3.connect(self.registry) as connection:
            connection.execute(
                "CREATE TABLE cells(name TEXT PRIMARY KEY, path TEXT NOT NULL, cell_type TEXT, "
                "description TEXT, created_at TEXT NOT NULL, updated_at TEXT NOT NULL, id TEXT, "
                "lifecycle TEXT DEFAULT 'static', active INTEGER DEFAULT 1, origin TEXT)"
            )
            for name, path in (("test-db", self.target), ("v256", self.derived)):
                connection.execute(
                    "INSERT INTO cells VALUES(?,?,'test','','x','x',?,'static',1,'test')",
                    (name, str(path), name + "-id"),
                )
        with sqlite3.connect(self.target) as connection:
            connection.execute("CREATE TABLE _raw_chunks(id TEXT PRIMARY KEY, content TEXT, embedding BLOB, timestamp INTEGER)")
            connection.execute("CREATE TABLE _types_message(chunk_id TEXT PRIMARY KEY, type TEXT)")
            for identity, kind, timestamp, vector, content in ROWS:
                connection.execute("INSERT INTO _raw_chunks VALUES(?,?,?,?)", (identity, content, vector, timestamp))
                connection.execute("INSERT INTO _types_message VALUES(?,?)", (identity, kind))
        self.env = {
            **os.environ,
            "FLEXSQLITE_BIN": PINNED_SQLITE,
            "FLEXSQLITE_EXTENSIONS": str(EXTENSIONS),
            "FLEXSQL_REGISTRY": str(self.registry),
            "FLEXSQL_HISTORY_DB": str(self.root / "history.db"),
            "FLEX_HOME": str(self.flex_home),
        }
        self.env.pop("FLEXSQL_DATABASES", None)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def derive(self) -> None:
        with sqlite3.connect(self.derived) as connection:
            connection.execute('CREATE TABLE "test_db"(id TEXT PRIMARY KEY, v BLOB NOT NULL)')
            for identity, _, _, vector, _ in ROWS:
                connection.execute('INSERT INTO "test_db" VALUES(?,?)', (identity, vector))

    def run_sql(self, sql: str, *options: str, **env: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, str(FLEXSQL), "-json", *options, "test-db", sql],
            capture_output=True, text=True, env={**self.env, **env},
        )

    def rows(self, sql: str, *options: str, **env: str) -> list[dict]:
        result = self.run_sql(sql, *options, **env)
        self.assertEqual(result.returncode, 0, result.stderr)
        return json.loads(result.stdout or "[]")

    def test_whole_query_returns_ordered_records_with_time_and_content(self) -> None:
        rows = self.rows("algebra('top(3, centroid(a))')")
        self.assertEqual([r["id"] for r in rows], ["a", "b", "c"])
        self.assertAlmostEqual(rows[0]["score"], 1.0, places=5)
        self.assertAlmostEqual(rows[1]["score"], 2 ** -0.5, places=5)
        self.assertEqual(rows[0]["content"], "alpha")
        self.assertEqual(set(rows[0]), {"id", "score", "source_time", "content"})

    def test_derived_vectors_and_stored_embeddings_agree(self) -> None:
        stored = self.rows("algebra('top(4, centroid(a) - 0.5*centroid(c))')")
        self.derive()
        derived = self.rows("algebra('top(4, centroid(a) - 0.5*centroid(c))')")
        self.assertEqual([r["id"] for r in stored], [r["id"] for r in derived])
        for left, right in zip(stored, derived):
            self.assertAlmostEqual(left["score"], right["score"], places=5)

    def test_tables_kept_inside_the_database_are_read_without_the_derived_file(self) -> None:
        with sqlite3.connect(self.target) as connection:
            connection.execute("CREATE TABLE _srv(id TEXT PRIMARY KEY, v BLOB NOT NULL)")
            connection.execute("CREATE TABLE _srv_ids(n INTEGER PRIMARY KEY, id TEXT NOT NULL UNIQUE, rid INTEGER, ts INTEGER)")
            connection.execute("CREATE TABLE _srv_i8(n INTEGER PRIMARY KEY, q BLOB NOT NULL)")
            connection.execute("CREATE TABLE _srv_win(id TEXT NOT NULL, w INTEGER NOT NULL, v BLOB NOT NULL, PRIMARY KEY (id, w)) WITHOUT ROWID")
            connection.execute("CREATE TABLE _srv_meta(key TEXT PRIMARY KEY, value TEXT)")
            connection.execute("CREATE TABLE _vector_changes(relation TEXT, rid INTEGER, generation INTEGER)")
            connection.execute("INSERT INTO _srv_meta VALUES ('_srv:generation', '0')")
            for n, (identity, _, timestamp, vector, _) in enumerate(ROWS, 1):
                connection.execute("INSERT INTO _srv VALUES(?,?)", (identity, vector))
                connection.execute("INSERT INTO _srv_ids VALUES(?,?,?,?)", (n, identity, n, timestamp))
        # No derived vector file exists and the call is scoped to this database alone.
        program = "algebra('top(3, similar(alpha))')"
        scoped = self.rows(f"SELECT id FROM {program}", FLEXSQL_DATABASES="test-db", FLEXSQL_ALGEBRA_CODES="0")
        self.assertEqual(len(scoped), 3)
        explained = self.rows("algebra('explain top(3, similar(alpha))')", FLEXSQL_DATABASES="test-db", FLEXSQL_ALGEBRA_CODES="0")
        self.assertIn('"_srv"', explained[0]["sql"])
        self.assertNotIn("v256", explained[0]["sql"])

    def test_mask_restricts_support_before_scoring(self) -> None:
        rows = self.rows("algebra('top(4, type(user_prompt) ▷ centroid(c))')")
        self.assertEqual([r["id"] for r in rows], ["b", "a", "d"])

    def test_ties_break_by_id(self) -> None:
        rows = self.rows("algebra('top(4, centroid(d))')")
        self.assertEqual([r["id"] for r in rows], ["d", "a", "b", "c"])

    def test_centroid_of_a_selection(self) -> None:
        rows = self.rows("algebra('top(1, centroid(top(2, centroid(c))))')")
        self.assertEqual(rows[0]["id"], "b")

    def test_earliest_orders_the_relevant_pool_by_time_and_drops_untimed_rows(self) -> None:
        rows = self.rows("algebra('earliest(4, centroid(a))')")
        self.assertEqual([r["id"] for r in rows], ["a", "c", "b"])

    def test_threshold_keeps_scores_at_or_above_it(self) -> None:
        rows = self.rows("algebra('top(4, threshold(0.5, centroid(a)))')")
        self.assertEqual([r["id"] for r in rows], ["a", "b"])

    def test_a_form_inside_sql_is_a_relation_of_id_and_score(self) -> None:
        rows = self.rows(
            "SELECT t.type, count(*) AS n FROM algebra('top(3, centroid(a))') AS s "
            "JOIN _types_message AS t ON t.chunk_id = s.id GROUP BY 1 ORDER BY 1;"
        )
        self.assertEqual(rows, [{"type": "assistant", "n": 1}, {"type": "user_prompt", "n": 2}])

    def test_explain_returns_the_statement_and_it_runs(self) -> None:
        sql = self.rows("algebra('explain top(2, centroid(a))')")[0]["sql"]
        self.assertTrue(sql.startswith("WITH "))
        self.assertEqual([r["id"] for r in self.rows(sql)], ["a", "b"])

    def test_orient_lists_what_runs_here(self) -> None:
        rows = self.rows("algebra('orient')")
        self.assertIn("sql", {r["backend"] for r in rows})
        self.assertIn("engine only", {r["backend"] for r in rows})

    def test_refusals_name_the_operator(self) -> None:
        result = self.run_sql("algebra('top(2, expand(centroid(a)))')")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("expand() has no SQL form", result.stderr)

    def test_a_scoped_call_needs_the_derived_vectors_in_scope(self) -> None:
        self.derive()
        refused = self.run_sql("algebra('top(1, centroid(a))')", FLEXSQL_DATABASES="test-db")
        self.assertNotEqual(refused.returncode, 0)
        self.assertIn("outside this call's scope", refused.stderr)
        rows = self.rows("algebra('top(1, centroid(a))')", FLEXSQL_DATABASES="test-db,v256")
        self.assertEqual(rows[0]["id"], "a")

    def test_a_scoped_raw_predicate_cannot_reach_a_file(self) -> None:
        result = self.run_sql(
            "algebra('top(1, raw(id IN (SELECT name FROM fsdir(''/etc''))) ▷ centroid(a))')",
            FLEXSQL_DATABASES="test-db",
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("fsdir", result.stderr)

    def test_sql_without_a_form_is_untouched(self) -> None:
        rows = self.rows("SELECT 'algebra(''x'')' AS text, count(*) AS n FROM _raw_chunks;")
        self.assertEqual(rows, [{"text": "algebra('x')", "n": 4}])


if __name__ == "__main__":
    unittest.main()


@unittest.skipUnless((EXTENSIONS / "vec0.so").is_file() and Path(PINNED_SQLITE).is_file(), "needs the pinned shell and sqlite-vec")
class CodesTests(unittest.TestCase):
    """The codes form returns exactly what the full scan returns, hidden rows excluded."""

    def setUp(self) -> None:
        import random
        self.tmp = tempfile.TemporaryDirectory()
        self.db = Path(self.tmp.name) / "t.db"
        rng = random.Random(11)
        con = sqlite3.connect(self.db)
        con.execute("CREATE TABLE t(id TEXT PRIMARY KEY, v BLOB NOT NULL)")
        con.execute("CREATE TABLE t_ids(n INTEGER PRIMARY KEY, id TEXT NOT NULL UNIQUE)")
        con.execute("CREATE TABLE t_i8(n INTEGER PRIMARY KEY, q BLOB NOT NULL)")
        con.execute("CREATE TABLE _edges_source(chunk_id TEXT, source_id TEXT)")
        con.execute("CREATE TABLE _coding_agent_source_visibility(source_id TEXT PRIMARY KEY, visible INTEGER)")
        for i in range(600):
            x = [rng.gauss(0, 1) for _ in range(DIMENSIONS)]
            norm = sum(c * c for c in x) ** 0.5
            con.execute("INSERT INTO t VALUES (?, ?)", (f"r{i:03d}", struct.pack(f"{DIMENSIONS}f", *[c / norm for c in x])))
            con.execute("INSERT INTO _edges_source VALUES (?, ?)", (f"r{i:03d}", f"s{i % 30}"))
        con.executemany("INSERT INTO _coding_agent_source_visibility VALUES (?, ?)", [(f"s{j}", 0 if j == 3 else 1) for j in range(30)])
        con.execute("INSERT INTO t_ids(id) SELECT id FROM t ORDER BY id")
        con.commit()
        con.close()
        self.shell("INSERT INTO t_i8(n, q) SELECT m.n, vec_quantize_int8(vec_add(t.v, t.v), 'unit') FROM t_ids AS m JOIN t ON t.id = m.id ORDER BY m.n;")

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def shell(self, sql: str) -> str:
        result = subprocess.run([PINNED_SQLITE, "-cmd", f".load {EXTENSIONS / 'vec0'}", "-json", str(self.db), sql],
                                capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        return result.stdout

    def rows(self, program: str, codes) -> list:
        tables = {"_edges_source", "_coding_agent_source_visibility"}
        sql = compile_program(program, vectors="t", tables=tables, codes=codes)
        return json.loads(self.shell(f"SELECT id, score FROM ({sql}) ORDER BY ord;") or "[]")

    def test_codes_equal_full_scan_and_hide_hidden_sources(self) -> None:
        hidden = {f"r{i:03d}" for i in range(600) if i % 30 == 3}
        for seed in ("r000", "r017", "r250", "r599", "r003"):
            program = f"top(10, centroid({seed}))"
            coded, full = self.rows(program, ("t_ids", "t_i8")), self.rows(program, None)
            self.assertEqual([r["id"] for r in coded], [r["id"] for r in full], program)
            for a, b in zip(coded, full):
                self.assertAlmostEqual(a["score"], b["score"], places=9)
            self.assertFalse(hidden & {r["id"] for r in coded}, program)

"""The SQL backend: shape of the compiled statement (no database needed)."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "module", "algebra"))

from lower_sql import Unsupported, compile_program  # noqa: E402

CODES = ('s."t_ids"', 's."t_i8"')
POLICY = {"_coding_agent_source_visibility", "_edges_source", "_types_message"}


def test_plain_program_reads_codes():
    sql = compile_program("top(10, similar(x))", vectors='s."t"', tables=set(), codes=CODES)
    assert 's."t_i8"' in sql and "32 / 255.0" in sql


def test_bent_or_masked_program_scans_full_vectors():
    for program in ("top(10, similar(x) - 0.5*similar(y))",
                    "top(10, type(user_prompt) ▷ similar(x))",
                    "top(10, decay(30) ⊙ similar(x))"):
        sql = compile_program(program, vectors='s."t"', tables=POLICY, codes=CODES)
        assert 's."t_i8"' not in sql, program


def test_selection_ranks_only_the_rows_it_keeps():
    sql = compile_program("top(7, similar(x) - 0.5*similar(y))", vectors="v", tables=set())
    assert "LIMIT 7)" in sql and sql.rindex("row_number()") < sql.rindex("LIMIT 7")


def test_hidden_sessions_are_excluded_on_every_path():
    for codes in (None, CODES):
        sql = compile_program("top(5, similar(x))", vectors='s."t"', tables=POLICY, codes=codes)
        assert "_coding_agent_source_visibility" in sql and ("NOT IN" in sql or "NOT EXISTS" in sql)


def test_no_policy_no_mask():
    sql = compile_program("top(5, similar(x))", vectors="v", tables=set())
    assert "_coding_agent_source_visibility" not in sql


def test_unsupported_is_named():
    try:
        compile_program("top(5, kw(x))", vectors="v", tables=set())
    except Unsupported as error:
        assert "kw()" in str(error)
    else:
        raise AssertionError("kw() should be refused")

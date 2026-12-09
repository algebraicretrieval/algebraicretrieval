"""The algebra module's programs for flex's daily door check.

The door check sends each (database, sql) through the engine's flex search, the
flexSQL shell and the flexSQL MCP shim, and the doors must agree.
"""

_PROGRAMS = (
    "top(10, similar(sqlite as agent memory))",
    "top(5, type(user_prompt) ▷ similar(what flex is meant to be))",
    "top(5, similar(how the engine stores vectors) - 0.5*similar(test fixtures))",
)

PROGRAMS = [
    (database, f"SELECT id, score FROM algebra('{program}');")
    for database in ("claude_code", "codex", "pi")
    for program in _PROGRAMS
]

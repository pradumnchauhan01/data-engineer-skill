"""The agent's tools: the only things it can do with the database.

Safety comes in layers, so one mistake can't do damage on its own:

1. The database must be a real SQLite file inside the project folder.
   Files named .env are refused without being opened.
2. The database is opened READ-ONLY.
3. SQLite itself only allows reading: an allowlist inside the database engine
   blocks writes, ATTACH (opening other files), PRAGMA (changing settings) and
   loading extensions, whatever the query looks like.
4. Each query is checked first: one statement, starting with SELECT or WITH.
5. At most MAX_ROWS rows come back, and a query is stopped after the time limit.
6. Keys and email addresses are hidden in results before Claude sees them.
"""

from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path

from agent.redact import redact

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MAX_ROWS = 50
TIME_LIMIT_SECONDS = 5.0
ALLOWED_FIRST_WORDS = ("select", "with")
SQLITE_HEADER = b"SQLite format 3\x00"

# What SQLite may do while running a query. Everything else is denied.
_ALLOWED_ACTIONS = {sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ,
                    sqlite3.SQLITE_FUNCTION, sqlite3.SQLITE_RECURSIVE}
_BLOCKED_FUNCTIONS = {"load_extension", "readfile", "writefile", "edit", "fts3_tokenizer"}


class QueryRejected(Exception):
    """The query broke a rule, so it was never run."""


class UnsafeDatabasePath(Exception):
    """The database path is outside the project folder, a secrets file or not SQLite."""


# --- Tool definitions: what Claude sees -------------------------------------
# Claude reads each name and description to decide when to call the tool.
# "strict": True makes the API guarantee the inputs match the schema.

TOOL_DEFINITIONS = [
    {
        "name": "get_schema",
        "description": (
            "List every table in the database as its CREATE TABLE statement "
            "(columns, types and comments), with the number of rows in each table. "
            "Call this before writing any SQL."
        ),
        "strict": True,
        "input_schema": {
            "type": "object",
            "properties": {},
            "required": [],
            "additionalProperties": False,
        },
    },
    {
        "name": "run_sql",
        "description": (
            "Run one read-only SQLite query and get the result as JSON "
            f"(column names and up to {MAX_ROWS} rows). The query must be a single "
            "statement starting with SELECT or WITH. Anything that changes data is "
            "blocked. If the query has an error, the error message comes back so "
            "you can fix it and try again."
        ),
        "strict": True,
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "One SQLite SELECT or WITH statement.",
                }
            },
            "required": ["query"],
            "additionalProperties": False,
        },
    },
]


# --- Opening the database safely ---------------------------------------------

def check_database_path(db_path: Path | str, allowed_root: Path | str = PROJECT_ROOT) -> Path:
    """Return the real path of a safe database file, or raise UnsafeDatabasePath (layer 1)."""
    given = Path(db_path)
    if given.name.lower().startswith(".env"):
        raise UnsafeDatabasePath("Refusing to open a .env file: it may contain secrets.")
    root = Path(allowed_root).resolve()
    path = given.resolve()  # follows links, so a link can't point outside the folder
    if path.name.lower().startswith(".env"):
        raise UnsafeDatabasePath("Refusing to open a .env file: it may contain secrets.")
    if not path.is_relative_to(root):
        raise UnsafeDatabasePath(
            f"The database must be inside the project folder ({root}). Copy it there first.")
    if not path.exists():
        raise FileNotFoundError(
            f"No database at {path}. Create it first with: python create_sample_db.py")
    if not path.is_file():
        raise UnsafeDatabasePath(f"{path} is not a file.")
    with path.open("rb") as file:
        if file.read(len(SQLITE_HEADER)) != SQLITE_HEADER:
            raise UnsafeDatabasePath(f"{path} is not an SQLite database.")
    return path


def _authorize(action: int, arg1, arg2, db_name, trigger) -> int:
    """SQLite asks this before every step of a query (layer 3)."""
    if action not in _ALLOWED_ACTIONS:
        return sqlite3.SQLITE_DENY
    if action == sqlite3.SQLITE_FUNCTION and str(arg2).lower() in _BLOCKED_FUNCTIONS:
        return sqlite3.SQLITE_DENY
    return sqlite3.SQLITE_OK


def connect_read_only(db_path: Path | str,
                      allowed_root: Path | str = PROJECT_ROOT) -> sqlite3.Connection:
    """Open the database so that nothing can write to it (layers 1 to 3)."""
    path = check_database_path(db_path, allowed_root)
    conn = sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True)
    conn.execute("PRAGMA query_only = ON")  # a second lock on the same door
    conn.set_authorizer(_authorize)  # from now on, only reading is allowed
    return conn


# --- The tools ------------------------------------------------------------------

def check_query(query: str) -> str:
    """Return the query ready to run, or raise QueryRejected (layer 4)."""
    cleaned = query.strip()
    if cleaned.endswith(";"):
        cleaned = cleaned[:-1].rstrip()
    if not cleaned:
        raise QueryRejected("The query is empty.")
    if ";" in cleaned:
        raise QueryRejected("Send one statement at a time (no ';' in the middle).")
    first_word = cleaned.split(None, 1)[0].lower()
    if first_word not in ALLOWED_FIRST_WORDS:
        raise QueryRejected(
            f"Only queries that start with SELECT or WITH are allowed, not {first_word.upper()}."
        )
    return cleaned


def run_sql(conn: sqlite3.Connection, query: str,
            max_rows: int = MAX_ROWS, time_limit: float = TIME_LIMIT_SECONDS) -> dict:
    """Check and run one query. Returns columns, rows and whether rows were cut off."""
    sql = check_query(query)

    # Layer 5: SQLite calls this function while it works; returning 1 stops the query.
    deadline = time.monotonic() + time_limit
    conn.set_progress_handler(lambda: 1 if time.monotonic() > deadline else 0, 1000)
    try:
        cursor = conn.execute(sql)
        rows = cursor.fetchmany(max_rows + 1)  # one extra row tells us if there were more
    except sqlite3.DatabaseError as error:  # also covers OperationalError
        if "interrupted" in str(error):
            raise QueryRejected(
                f"The query took longer than {time_limit:g} seconds and was stopped.") from error
        if "not authorized" in str(error):
            raise QueryRejected(
                "Not allowed: this tool can only read data (no writes, ATTACH, PRAGMA "
                "or extensions).") from error
        raise
    finally:
        conn.set_progress_handler(None, 0)

    columns = [description[0] for description in cursor.description or []]
    return {
        "columns": columns,
        "rows": [list(row) for row in rows[:max_rows]],
        "row_count": min(len(rows), max_rows),
        "truncated": len(rows) > max_rows,
    }


def get_schema(conn: sqlite3.Connection) -> str:
    """Every table's CREATE statement and row count, as plain text."""
    tables = conn.execute(
        "SELECT name, sql FROM sqlite_master WHERE type = 'table' ORDER BY name"
    ).fetchall()
    parts = []
    for name, create_sql in tables:
        count = conn.execute(f'SELECT COUNT(*) FROM "{name}"').fetchone()[0]
        parts.append(f"{create_sql.strip()};\n-- {name} has {count} rows")
    return "\n\n".join(parts) or "The database has no tables."


def run_tool(conn: sqlite3.Connection, name: str, tool_input: dict) -> tuple[str, bool]:
    """Run the tool Claude asked for. Returns (result text, is_error).

    Errors are sent back to Claude instead of crashing the program, so it can
    read the message, fix its SQL and try again: think, act, check, repeat.
    Results are filtered so keys and email addresses never reach Claude (layer 6).
    """
    try:
        if name == "get_schema":
            return redact(get_schema(conn)), False
        if name == "run_sql":
            result = run_sql(conn, tool_input["query"])
            return redact(json.dumps(result, default=str)), False
        return f"Unknown tool: {name}", True
    except QueryRejected as error:
        return f"Query rejected: {error}", True
    except sqlite3.Error as error:
        return redact(f"SQLite error: {error}"), True

"""Store each commit's functions in Postgres, keeping every distinct function body once.

Two tables:

    bodies     one row per distinct function text, keyed by its SHA-256 hash,
               with the tokens that search matches against
    functions  one row per function per commit: where it is and which body it has

Most functions don't change from one commit to the next, so indexing another
commit adds rows to `functions` but only stores the bodies that are new.

Start the database with `docker compose up -d`. If you change code_tokens(),
drop both tables, because the stored tokens are only computed once per body.
"""

import hashlib
import re
from dataclasses import dataclass

import psycopg

from code_recall.parse import Function

DATABASE_URL = "postgresql://code_recall:code_recall@127.0.0.1:5432/code_recall"

TABLES = """
CREATE TABLE IF NOT EXISTS bodies (
    hash   text PRIMARY KEY,  -- SHA-256 of the source
    source text NOT NULL,     -- the function's text, decorators included
    tokens text[] NOT NULL,   -- code_tokens(source)
    tsv    tsvector NOT NULL  -- the same tokens at their positions, for Postgres full-text search
);
CREATE TABLE IF NOT EXISTS functions (
    commit_hash text NOT NULL,
    position    integer NOT NULL,  -- file order within the commit: path, then line
    path        text NOT NULL,
    qualname    text NOT NULL,
    start_line  integer NOT NULL,
    end_line    integer NOT NULL,
    body_hash   text NOT NULL REFERENCES bodies (hash),
    PRIMARY KEY (commit_hash, position)
);
"""

IDENTIFIER = re.compile(r"[A-Za-z0-9_]+")
# One part of an identifier: a run of capitals not followed by a lowercase letter
# ("HTTP" in "HTTPServer"), a lowercase word with an optional capital first, or digits.
PART = re.compile(r"[A-Z]+(?![a-z])|[A-Z]?[a-z]+|[0-9]+")
# Postgres refuses longer words in a tsvector.
MAX_TSVECTOR_WORD = 2047


def split_identifier(word: str) -> list[str]:
    """open_session and openSession both give ["open", "session"]."""
    return [part.lower() for part in PART.findall(word)]


def code_tokens(text: str) -> list[str]:
    """Every identifier in the text, lowercased, each followed by its parts when
    they differ from the whole word.

    "self.openSession()" gives ["self", "opensession", "open", "session"].
    """
    tokens = []
    for word in IDENTIFIER.findall(text):
        whole = word.lower()
        parts = split_identifier(word)
        tokens.append(whole)
        if parts != [whole]:
            tokens.extend(parts)
    return tokens


def tsvector_text(tokens: list[str]) -> str:
    """The tokens written as a Postgres tsvector, each at its position, so that
    Postgres can count repeats.

    Written by hand because Postgres's own word splitter would turn open_session
    into "open" and "session" and lose the whole name. Tokens hold only
    [a-z0-9_], so they need no escaping.
    """
    return " ".join(
        f"'{token}':{i}" for i, token in enumerate(tokens, 1) if len(token) <= MAX_TSVECTOR_WORD
    )


def body_hash(source: str) -> str:
    return hashlib.sha256(source.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class StoredFunction:
    path: str
    qualname: str
    start: int
    end: int
    tokens: list[str]

    @property
    def id(self) -> str:
        return f"{self.path}::{self.qualname}"


def create_tables(conn: psycopg.Connection) -> None:
    conn.execute(TABLES)


def connect(url: str = DATABASE_URL) -> psycopg.Connection:
    """Open a connection and create the tables if they don't exist yet."""
    conn = psycopg.connect(url, autocommit=True)
    create_tables(conn)
    return conn


def is_indexed(conn: psycopg.Connection, commit: str) -> bool:
    """True if the commit's functions are stored. Always False for a commit with none."""
    row = conn.execute(
        "SELECT EXISTS (SELECT 1 FROM functions WHERE commit_hash = %s)", (commit,)
    ).fetchone()
    return row[0]


def index_commit(conn: psycopg.Connection, commit: str, functions: list[Function]) -> int:
    """Store the commit's functions, given in file order. Returns how many new bodies
    were stored; bodies stored for earlier commits are reused.

    It all happens in one transaction, so a commit is either fully stored or not at all.
    Indexing the same commit twice is an error.
    """
    hashes = [body_hash(f.source) for f in functions]
    with conn.transaction():
        known = {
            row[0]
            for row in conn.execute("SELECT hash FROM bodies WHERE hash = ANY(%s)", (hashes,))
        }
        new_bodies = {}
        for f, h in zip(functions, hashes):
            if h not in known:
                new_bodies[h] = f.source

        body_rows = []
        for h, source in new_bodies.items():
            tokens = code_tokens(source)
            body_rows.append((h, source, tokens, tsvector_text(tokens)))
        function_rows = [
            (commit, position, f.path, f.qualname, f.start, f.end, h)
            for position, (f, h) in enumerate(zip(functions, hashes))
        ]
        with conn.cursor() as cur:
            cur.executemany(
                "INSERT INTO bodies (hash, source, tokens, tsv) VALUES (%s, %s, %s, %s::tsvector)",
                body_rows,
            )
            cur.executemany(
                "INSERT INTO functions"
                " (commit_hash, position, path, qualname, start_line, end_line, body_hash)"
                " VALUES (%s, %s, %s, %s, %s, %s, %s)",
                function_rows,
            )
    return len(new_bodies)


def load_functions(conn: psycopg.Connection, commit: str) -> list[StoredFunction]:
    """The commit's functions with their tokens, in file order."""
    rows = conn.execute(
        """
        SELECT f.path, f.qualname, f.start_line, f.end_line, b.tokens
        FROM functions f JOIN bodies b ON b.hash = f.body_hash
        WHERE f.commit_hash = %s
        ORDER BY f.position
        """,
        (commit,),
    ).fetchall()
    return [StoredFunction(*row) for row in rows]

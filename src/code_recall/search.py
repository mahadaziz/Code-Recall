"""Search one commit's stored functions three ways. Each returns every function at
the commit, best match first, and ties keep file order.

Keyword search is BM25, computed in Python. A query token adds more to a
function's score when it is rare among the commit's functions, when it appears
often in the function, and when the function is short. Code is split into tokens
by store.code_tokens and the query by query_tokens, so a query for "session"
finds both open_session and openSession. Postgres full-text search (ts_rank) was
scored too and tied with BM25 on Flask; see docs/decisions.md.

Vector search compares the question's vector with every function's vector at the
commit, in Postgres. It finds functions with a similar meaning even when they
share no words with the question.

Combined search merges the two rankings with reciprocal rank fusion.
"""

import contextlib
import math
import re
import sys
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import psycopg

from code_recall import embed, store
from code_recall.fusion import rrf
from code_recall.gitsource import GitRepo
from code_recall.store import StoredFunction, split_identifier, vector_text

COMMON_WORDS = {
    "a", "add", "added", "adds", "all", "allow", "allows", "also", "an", "and", "are", "as",
    "at", "be", "by", "do", "does", "don", "fix", "fixed", "fixes", "for", "from", "if", "in",
    "into", "is", "it", "its", "make", "makes", "more", "new", "no", "not", "now", "of", "on",
    "only", "or", "remove", "removed", "s", "t", "that", "the", "this", "to", "use", "used",
    "using", "when", "with",
}  # fmt: skip

# BM25's two settings. K1 limits how much repeating a word helps; B sets how
# much a long function is marked down.
K1 = 1.2
B = 0.75

# Reciprocal rank fusion's setting. A smaller RRF_K makes a top place in either
# ranking count for more next to a low place in the other. Chosen on Flask in
# stage 3 from 1, 5, 10, 20, 30 and 60; see docs/decisions.md.
RRF_K = 1


def query_words(query: str) -> list[str]:
    """Words to search for: runs of [a-z0-9_] in the lowercased query, at least
    2 characters long, each kept once, without common words."""
    words = []
    for word in re.findall(r"[a-z0-9_]+", query.lower()):
        if len(word) >= 2 and word not in COMMON_WORDS and word not in words:
            words.append(word)
    return words


def query_tokens(query: str) -> list[str]:
    """The query words, each followed by its parts, split the way code_tokens splits
    identifiers in code. The parts follow the same rules as the words: at least
    2 characters, no common words, no repeats.

    "Fix send_file for utf8 names" gives ["send_file", "send", "file", "utf8", "utf", "names"].
    """
    tokens = []
    for word in query_words(query):
        for token in [word, *split_identifier(word)]:
            if len(token) >= 2 and token not in COMMON_WORDS and token not in tokens:
                tokens.append(token)
    return tokens


@dataclass(frozen=True)
class Hit:
    path: str
    qualname: str
    start: int
    end: int
    score: float

    @property
    def id(self) -> str:
        return f"{self.path}::{self.qualname}"


class Bm25:
    """BM25 over one commit's functions. Build it once, then search many times."""

    def __init__(self, functions: list[StoredFunction]):
        self.functions = functions
        # How often each token appears in each function, and each function's length.
        self.counts = [Counter(f.tokens) for f in functions]
        self.lengths = [len(f.tokens) for f in functions]
        self.average_length = sum(self.lengths) / len(functions) if functions else 0.0
        # How many functions contain each token at least once.
        self.functions_with = Counter()
        for counts in self.counts:
            self.functions_with.update(counts.keys())

    def idf(self, word: str) -> float:
        """How rare the word is: high if few functions contain it. Never below zero."""
        n = len(self.functions)
        having = self.functions_with[word]
        return math.log(1 + (n - having + 0.5) / (having + 0.5))

    def score(self, i: int, words: list[str]) -> float:
        """BM25 score of the i-th function for the query words."""
        total = 0.0
        for word in words:
            repeats = self.counts[i][word]
            if repeats:
                length_penalty = K1 * (1 - B + B * self.lengths[i] / self.average_length)
                total += self.idf(word) * repeats * (K1 + 1) / (repeats + length_penalty)
        return total

    def search(self, query: str) -> list[Hit]:
        words = query_tokens(query)
        hits = [
            Hit(f.path, f.qualname, f.start, f.end, self.score(i, words))
            for i, f in enumerate(self.functions)
        ]
        # Python's sort is stable, even with reverse=True, so ties keep file order.
        return sorted(hits, key=lambda hit: hit.score, reverse=True)


def vector_search(conn: psycopg.Connection, commit: str, query_vector, revision: str) -> list[Hit]:
    """Every function at the commit, most similar to the query vector first.

    The score is the cosine similarity, from -1 to 1. This is exact search: it
    compares the query with every function at the commit, with no approximate index.
    Every function needs a vector from this model revision; a missing one is an
    error, because that function could never be found.
    """
    rows = conn.execute(
        """
        SELECT f.path, f.qualname, f.start_line, f.end_line,
               1 - (v.vector <=> %(query)s::vector) AS similarity
        FROM functions f
        LEFT JOIN vectors v
            ON v.body_hash = f.body_hash AND v.path = f.path AND v.qualname = f.qualname
            AND v.model_revision = %(revision)s
        WHERE f.commit_hash = %(commit)s
        ORDER BY v.vector <=> %(query)s::vector, f.position
        """,
        {"query": vector_text(query_vector), "revision": revision, "commit": commit},
    ).fetchall()
    if any(similarity is None for *_, similarity in rows):
        raise ValueError(f"some functions at {commit} have no vector from {revision}")
    return [Hit(*row) for row in rows]


def combined_search(keyword_hits: list[Hit], vector_hits: list[Hit], k: int = RRF_K) -> list[Hit]:
    """Merge a keyword ranking and a vector ranking with reciprocal rank fusion.

    A definition is identified by its path and first line, which no two definitions
    share (two can share an ID, but not a first line). The score is the fused score.
    """
    hit_at = {(h.path, h.start): h for h in keyword_hits + vector_hits}
    fused = rrf(
        [[(h.path, h.start) for h in keyword_hits], [(h.path, h.start) for h in vector_hits]], k
    )
    return [
        Hit(hit_at[key].path, hit_at[key].qualname, hit_at[key].start, hit_at[key].end, score)
        for key, score in fused
    ]


def commit_search(
    conn: psycopg.Connection, commit: str, functions: list[StoredFunction], model
) -> Callable[[str], list[Hit]]:
    """The combined search over one indexed commit's functions.

    BM25 is built once here, so each search only embeds the question and asks
    Postgres for the vector ranking.
    """
    bm25 = Bm25(functions)

    def search(query: str) -> list[Hit]:
        query_vector = embed.embed_query(model, query)
        vector_hits = vector_search(conn, commit, query_vector, embed.REVISION)
        return combined_search(bm25.search(query), vector_hits)

    return search


def read_only_connection() -> psycopg.Connection:
    """A connection on which Postgres refuses any write."""
    conn = psycopg.connect(store.DATABASE_URL, autocommit=True)
    conn.execute("SET default_transaction_read_only = on")
    return conn


def open_commit(
    repo_path: Path, rev: str
) -> tuple[str, list[StoredFunction], Callable[[str], list[Hit]]]:
    """Get an indexed commit ready to search, read-only. Used by `serve` and `ask`.

    Returns the full commit hash, its functions in file order, and the combined
    search over them. Stops the program, naming the command to run, if the
    commit isn't indexed.
    """
    commit = GitRepo(repo_path).resolve(rev)
    conn = read_only_connection()
    if not store.is_indexed(conn, commit):
        sys.exit(f"{commit} isn't indexed. Run: code-recall index {repo_path} --commit {commit}")
    functions = store.load_functions(conn, commit)
    # The MCP server owns stdout. Model loading prints nothing there today;
    # this keeps it that way.
    with contextlib.redirect_stdout(sys.stderr):
        model = embed.load_model()
    return commit, functions, commit_search(conn, commit, functions, model)

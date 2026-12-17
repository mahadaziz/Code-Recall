"""Keyword search over one commit's stored functions, with BM25 computed in Python.

A query token adds more to a function's score when it is rare among the
commit's functions, when it appears often in the function, and when the
function is short. Code is split into tokens by store.code_tokens and the query
by query_tokens, so a query for "session" finds both open_session and openSession.

Search returns every function at the commit, best match first. Ties keep file order.

Postgres full-text search (ts_rank) was scored too and tied with BM25 on Flask;
see docs/decisions.md.
"""

import math
import re
from collections import Counter
from dataclasses import dataclass

from code_recall.store import StoredFunction, split_identifier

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

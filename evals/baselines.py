"""Simple search methods that ours has to beat.

Each takes the functions at the question's parent commit, in file order, and
returns them all, best match first. Query words come from search.query_words.
BM25, the strongest of them, lives in code_recall.search, because it is also
our own keyword search.
"""

import random

from code_recall.parse import Function


def random_rank(functions: list[Function], rng: random.Random) -> list[Function]:
    """A random order. The score to beat by any margin at all."""
    shuffled = list(functions)
    rng.shuffle(shuffled)
    return shuffled


def grep_rank(functions: list[Function], words: list[str]) -> list[Function]:
    """Most distinct query words found anywhere in the function's lowercased text first.

    Ties keep file order, because Python's sort is stable, even with reverse=True.
    """

    def words_found(f: Function) -> int:
        text = f.source.lower()
        return sum(1 for word in words if word in text)

    return sorted(functions, key=words_found, reverse=True)

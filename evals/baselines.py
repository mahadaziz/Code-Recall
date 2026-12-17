"""Simple search methods that ours has to beat.

Each takes the functions at the question's parent commit, in file order, and
returns them all, best match first.
"""

import random
import re

from code_recall.parse import Function

COMMON_WORDS = {
    "a", "add", "added", "adds", "all", "allow", "allows", "also", "an", "and", "are", "as",
    "at", "be", "by", "do", "does", "don", "fix", "fixed", "fixes", "for", "from", "if", "in",
    "into", "is", "it", "its", "make", "makes", "more", "new", "no", "not", "now", "of", "on",
    "only", "or", "remove", "removed", "s", "t", "that", "the", "this", "to", "use", "used",
    "using", "when", "with",
}  # fmt: skip


def query_words(subject: str) -> list[str]:
    """Words to search for: runs of [a-z0-9_] in the lowercased subject, at least
    2 characters long, each kept once, without common words."""
    words = []
    for word in re.findall(r"[a-z0-9_]+", subject.lower()):
        if len(word) >= 2 and word not in COMMON_WORDS and word not in words:
            words.append(word)
    return words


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

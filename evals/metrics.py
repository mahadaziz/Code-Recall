"""Scores for one question: how good is a ranked list of function IDs?

A function ID is "path::qualname", e.g. "src/flask/app.py::Flask.run".
"""

import math


def recall_at_k(ranked: list[str], relevant: set[str], k: int) -> float:
    """Share of the right answers that appear in the first k entries of `ranked`.

    ranked:   function IDs, best match first. The same ID can appear more than once,
              because several definitions can share an ID (typing overloads, or a
              property's getter and setter). Every entry takes up one position, but an
              ID that appears twice in the top k still counts only once.
    relevant: the right answers. Never empty.
    k:        how many entries from the top to look at. `ranked` may be shorter.

    Returns a number from 0.0 to 1.0.

    >>> recall_at_k(["a", "x", "b"], {"a", "b"}, k=2)
    0.5
    """
    seen = set()
    found = 0
    for i, id in enumerate(ranked):
        if i >= k:
            break
        if id in relevant and id not in seen:
            found += 1
            seen.add(id)
    return found / len(relevant) if relevant else 0.0


def reciprocal_rank(ranked: list[str], relevant: set[str]) -> float:
    """1 / (position of the first right answer in `ranked`), counting from 1.

    Returns 0.0 if no right answer appears at all. Positions count entries, so
    repeated IDs take up positions like any other entry.

    >>> reciprocal_rank(["x", "y", "a"], {"a", "b"})
    0.3333333333333333
    """
    for i, id in enumerate(ranked):
        if id in relevant:
            return 1.0 / (i + 1)
    return 0.0


def p95(values: list[float]) -> float:
    """The 95th percentile by the nearest-rank method: the smallest value that
    at least 95% of the values are at or below."""
    ordered = sorted(values)
    return ordered[math.ceil(0.95 * len(ordered)) - 1]

"""Merge several rankings of the same functions into one, with reciprocal rank fusion.

Keyword search and vector search each rank every function at a commit. Their
scores are on different scales (BM25 has no upper limit, while cosine similarity
is at most 1), so adding them would let one drown out the other. Reciprocal rank
fusion ignores the scores and uses only each function's place in each ranking.
"""

from collections.abc import Hashable


def rrf(rankings: list[list[Hashable]], k: int = 60) -> list[tuple[Hashable, float]]:
    """Merge rankings into one, best first.

    rankings: lists of items, each best first. An item appears at most once in a
              list, but may be missing from some lists.
    k:        how slowly the reward shrinks further down a ranking. With a large k,
              first place is worth barely more than tenth. 60 comes from the paper
              that introduced the method (Cormack, Clarke and Buettcher, 2009).

    An item's score is the sum, over the rankings it appears in, of 1 / (k + rank),
    where rank counts from 1. A ranking the item is missing from adds nothing.

    Returns (item, score) pairs, highest score first. Ties keep the order in which
    items first appear when reading the whole first ranking, then the second, and so on.

    >>> rrf([["a", "b"], ["b", "c"]], k=60)  # scores rounded
    [('b', 0.0325), ('a', 0.0164), ('c', 0.0161)]
    """
    scores: dict[Hashable, float] = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            scores[item] = scores.get(item, 0.0) + 1 / (k + rank)
    return sorted(scores.items(), key=lambda pair: pair[1], reverse=True)

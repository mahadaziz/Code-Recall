import math

import pytest

from code_recall import store
from code_recall.parse import Function
from code_recall.search import Bm25, postgres_search, query_tokens, query_words


def functions(**sources: str) -> list[Function]:
    """One function per keyword argument, in the order given, all in m.py."""
    return [
        Function("m.py", name, i, i, source) for i, (name, source) in enumerate(sources.items())
    ]


def stored(fs: list[Function]) -> list[store.StoredFunction]:
    return [
        store.StoredFunction(f.path, f.qualname, f.start, f.end, store.code_tokens(f.source))
        for f in fs
    ]


# "app" is common and repeated in `one`; "cookie" is rare and appears once, in `two`.
COMMON_VS_RARE = functions(
    one="def one(app):\n    return app.app + app + app",
    two="def two(x):\n    return cookie",
    three="def three(app):\n    pass",
    four="def four(app):\n    pass",
)

SNAKE_CASE = functions(
    start="def start(app):\n    open(session)",
    open_session="def open_session(app):\n    pass",
)


def test_query_words():
    subject = "Don't fail when the app's static_folder is None, or the app is None"
    # "don", "when", "the", "is" and "or" are common words; "t" and "s" are too short.
    assert query_words(subject) == ["fail", "app", "static_folder", "none"]


def test_query_tokens_split_words_like_code():
    assert query_tokens("Fix send_file for utf8 names") == [
        "send_file", "send", "file", "utf8", "utf", "names",
    ]  # fmt: skip
    # Parts follow the query-word rules: "is" is a common word and "x" is too short.
    assert query_tokens("is_null_session x_forwarded") == [
        "is_null_session", "null", "session", "x_forwarded", "forwarded",
    ]  # fmt: skip


def test_bm25_score_by_hand():
    bm25 = Bm25([
        store.StoredFunction("m.py", "a", 1, 1, ["cookie", "x"]),
        store.StoredFunction("m.py", "b", 2, 2, ["y", "z"]),
    ])  # fmt: skip
    # idf = ln(1 + (2 - 1 + 0.5) / (1 + 0.5)) = ln 2. Both functions have the average
    # length, so the word's part is 1 * 2.2 / (1 + 1.2) = 1.
    hits = bm25.search("cookie")
    assert [h.qualname for h in hits] == ["a", "b"]
    assert hits[0].score == pytest.approx(math.log(2))
    assert hits[1].score == 0


def test_bm25_puts_a_rare_word_above_a_repeated_common_one():
    hits = Bm25(stored(COMMON_VS_RARE)).search("app cookie")
    assert hits[0].qualname == "two"


def test_bm25_matches_parts_of_identifiers():
    hits = Bm25(
        stored(functions(a="def a():\n    pass", b="def b(self):\n    self.openSession()"))
    ).search("session")
    assert [h.qualname for h in hits] == ["b", "a"]


def test_bm25_ranks_the_whole_name_above_its_parts_alone():
    # The query open_session also searches for "open" and "session", which `start` has.
    hits = Bm25(stored(SNAKE_CASE)).search("open_session")
    assert [h.qualname for h in hits] == ["open_session", "start"]
    assert hits[0].score > hits[1].score > 0


def test_bm25_keeps_file_order_for_ties():
    hits = Bm25(stored(COMMON_VS_RARE)).search("nothing matches this")
    assert [h.qualname for h in hits] == ["one", "two", "three", "four"]


def test_postgres_ignores_how_rare_a_word_is(db):
    store.index_commit(db, "c1", COMMON_VS_RARE)
    hits = postgres_search(db, "c1", "app cookie")
    # ts_rank counts the five "app"s in `one` and doesn't care that most functions have it.
    assert hits[0].qualname == "one"


def test_postgres_ranks_the_whole_name_above_its_parts_alone(db):
    store.index_commit(db, "c1", SNAKE_CASE)
    hits = postgres_search(db, "c1", "open_session")
    assert [h.qualname for h in hits] == ["open_session", "start"]
    assert hits[0].score > hits[1].score > 0


def test_postgres_searches_one_commit_and_keeps_file_order_for_ties(db):
    store.index_commit(db, "c1", COMMON_VS_RARE)
    store.index_commit(db, "c2", SNAKE_CASE)
    hits = postgres_search(db, "c1", "nothing matches this")
    assert [h.qualname for h in hits] == ["one", "two", "three", "four"]


def test_a_query_of_only_common_words_keeps_file_order(db):
    assert query_words("Fix it for the") == []
    store.index_commit(db, "c1", COMMON_VS_RARE)
    for hits in [
        postgres_search(db, "c1", "Fix it for the"),
        Bm25(stored(COMMON_VS_RARE)).search("Fix it for the"),
    ]:
        assert [h.qualname for h in hits] == ["one", "two", "three", "four"]
        assert all(h.score == 0 for h in hits)

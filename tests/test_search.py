import math

import pytest
from pytest import approx

from code_recall import store
from code_recall.parse import Function
from code_recall.search import Bm25, Hit, combined_search, query_tokens, query_words, vector_search


def functions(**sources: str) -> list[Function]:
    """One function per keyword argument, in the order given, all in m.py."""
    return [
        Function("m.py", name, i, i, source) for i, (name, source) in enumerate(sources.items())
    ]


def stored(fs: list[Function]) -> list[store.StoredFunction]:
    return [
        store.StoredFunction(
            f.path, f.qualname, f.start, f.end, f.source, store.code_tokens(f.source)
        )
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
        store.StoredFunction("m.py", "a", 1, 1, "", ["cookie", "x"]),
        store.StoredFunction("m.py", "b", 2, 2, "", ["y", "z"]),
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


def test_a_query_of_only_common_words_keeps_file_order():
    assert query_words("Fix it for the") == []
    hits = Bm25(stored(COMMON_VS_RARE)).search("Fix it for the")
    assert [h.qualname for h in hits] == ["one", "two", "three", "four"]
    assert all(h.score == 0 for h in hits)


def test_search_over_stored_functions_sees_one_commit(db):
    store.index_commit(db, "c1", COMMON_VS_RARE)
    store.index_commit(db, "c2", SNAKE_CASE)
    hits = Bm25(store.load_functions(db, "c2")).search("open_session")
    assert [h.id for h in hits] == ["m.py::open_session", "m.py::start"]


def key(f: Function) -> tuple[str, str, str]:
    return (store.body_hash(f.source), f.path, f.qualname)


def axis(i: int) -> list[float]:
    """768 numbers, all 0 except a 1 at position i."""
    vector = [0.0] * 768
    vector[i] = 1.0
    return vector


def test_vector_search_ranks_by_cosine_similarity_and_keeps_file_order_for_ties(db):
    fs = functions(a="def a(): 1", b="def b(): 2", c="def c(): 3", d="def d(): 4")
    store.index_commit(db, "c1", fs)
    store.index_commit(db, "c2", functions(e="def e(): 5"))
    vectors = [axis(0), axis(1), [0.6, 0.8] + [0.0] * 766, axis(1)]
    store.save_vectors(db, "rev1", [key(f) for f in fs], vectors)

    hits = vector_search(db, "c1", axis(1), "rev1")

    # b and d point the same way as the query; b comes first in the file.
    assert [h.qualname for h in hits] == ["b", "d", "c", "a"]
    assert [h.score for h in hits] == approx([1.0, 1.0, 0.8, 0.0], abs=1e-6)


def test_vector_search_refuses_a_commit_with_a_missing_vector(db):
    fs = functions(a="def a(): 1", b="def b(): 2")
    store.index_commit(db, "c1", fs)
    store.save_vectors(db, "rev1", [key(fs[0])], [axis(0)])

    with pytest.raises(ValueError):
        vector_search(db, "c1", axis(0), "rev1")
    # A vector from another model revision doesn't count.
    store.save_vectors(db, "rev2", [key(fs[1])], [axis(1)])
    with pytest.raises(ValueError):
        vector_search(db, "c1", axis(0), "rev1")


def test_combined_search_keeps_definitions_that_share_an_id_apart():
    getter = Hit("a.py", "A.name", 1, 3, 9.0)
    setter = Hit("a.py", "A.name", 5, 7, 4.0)
    other = Hit("a.py", "A.other", 9, 10, 1.0)

    hits = combined_search([getter, setter, other], [setter, other, getter], k=60)

    # getter: 1/61 + 1/63, setter: 1/62 + 1/61, other: 1/63 + 1/62
    assert [(h.qualname, h.start, h.end) for h in hits] == [
        ("A.name", 5, 7),
        ("A.name", 1, 3),
        ("A.other", 9, 10),
    ]
    assert [h.score for h in hits] == approx([1 / 62 + 1 / 61, 1 / 61 + 1 / 63, 1 / 63 + 1 / 62])

import random

from code_recall.parse import Function
from evals.baselines import grep_rank, query_words, random_rank


def func(name: str, source: str) -> Function:
    return Function("m.py", name, 1, 1, source)


def test_query_words():
    subject = "Don't fail when the app's static_folder is None, or the app is None"
    # "don", "when", "the", "is" and "or" are common words; "t" and "s" are too short.
    assert query_words(subject) == ["fail", "app", "static_folder", "none"]


def test_grep_ranks_by_distinct_words_found_and_keeps_file_order_for_ties():
    funcs = [
        func("load_session", "def load_session(): pass"),
        func("zero", "def zero(): pass"),
        func("both", "def both():\n    SESSION = Cookie()"),
        func("cookie_jar", "def cookie_jar(): cookie = cookie"),
    ]
    ranked = grep_rank(funcs, ["session", "cookie"])
    assert [f.qualname for f in ranked] == ["both", "load_session", "cookie_jar", "zero"]


def test_random_rank_is_a_repeatable_shuffle():
    funcs = [func(str(i), "") for i in range(50)]
    first = random_rank(funcs, random.Random(0))
    again = random_rank(funcs, random.Random(0))
    assert first == again
    assert sorted(first, key=lambda f: int(f.qualname)) == funcs
    assert first != funcs

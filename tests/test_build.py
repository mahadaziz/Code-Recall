import pytest

from code_recall.gitsource import GitRepo
from code_recall.parse import parse_functions
from evals.build import (
    SKIP_WORDS,
    TARGETS,
    Target,
    build,
    changed_functions,
    count_marks,
    is_bot,
)


def funcs(code: str):
    return parse_functions("m.py", code.encode("utf-8"))


def test_is_bot():
    assert is_bot("dependabot[bot]")
    assert is_bot("pre-commit-ci[bot]")
    assert is_bot("ImgBotApp")
    assert not is_bot("Marc Hernandez Cabot")


@pytest.mark.parametrize(
    "subject",
    [
        "Fix typo in the session docs",
        "Formatting fixes for the app module",
        "Run black on the code base",
        "Bump the minimum Werkzeug version",
        "Handle errors in import of the app",
        "Add type hints to the app module",
        "Clean up the routing code here",
        'Revert "Add the new loader thing"',
        "Run pre-commit on everything again",
    ],
)
def test_skip_words_match_whole_words(subject):
    assert SKIP_WORDS.search(subject.lower())


@pytest.mark.parametrize(
    "subject",
    [
        "Make the blacklist configurable for users",  # "black" only as part of a word
        "Reformat the error page output",  # "format" only as part of a word
        "Store the app versioning info somewhere",
    ],
)
def test_skip_words_ignore_longer_words(subject):
    assert not SKIP_WORDS.search(subject.lower())


def test_flask_source_folders():
    flask = TARGETS["flask"]
    assert flask.is_source("src/flask/app.py")
    assert flask.is_source("flask/json/__init__.py")
    assert not flask.is_source("flask/testsuite/basic.py")
    assert not flask.is_source("tests/test_basic.py")
    assert not flask.is_source("src/flask/py.typed")


def test_changed_functions():
    before = funcs("def a(): pass\ndef b(): pass\ndef c(): pass\n")
    after = funcs("def c(): pass\ndef a(): return 1\ndef new(): pass\n")
    # a changed, b was removed, c only moved, new didn't exist before.
    assert changed_functions(before, after) == ["m.py::a", "m.py::b"]


def test_definitions_sharing_an_id_change_together():
    getter = "class C:\n    @property\n    def v(self): pass\n"
    with_setter = getter + "    @v.setter\n    def v(self, x): pass\n"
    assert changed_functions(funcs(getter), funcs(with_setter)) == ["m.py::C.v"]
    assert changed_functions(funcs(with_setter), funcs(with_setter)) == []


APP = "def a():\n    return 1\n\n\ndef b():\n    return 2\n\n\ndef c():\n    return 3\n"


def test_build_applies_every_rule(tiny_repo):
    t = tiny_repo
    t.commit(
        "Start the project with an app",
        {
            "pkg/app.py": APP,
            "pkg/util.py": "def helper():\n    return 0\n",
            "pkg/vendor/lib.py": "def vendored():\n    return 0\n",
            "README": "hi\n",
        },
        date="2014-01-01T12:00:00+00:00",
    )
    app = APP.replace("return 1", "return 10")
    t.commit("Change what a returns now", {"pkg/app.py": app}, date="2014-06-01T12:00:00+00:00")
    app = app.replace("return 10", "return 11").replace("return 2", "return 22")
    kept_1 = t.commit("Make the session cookie secure", {"pkg/app.py": app, "README": "x\n"})
    t.commit("Fix typo in the helper function", {"pkg/util.py": "def helper():\n    return 1\n"})
    t.commit(
        "Change the helper return value",
        {"pkg/util.py": "def helper():\n    return 2\n"},
        author="dependabot[bot]",
    )
    t.commit("Tweak helper", {"pkg/util.py": "def helper():\n    return 3\n"})
    app += "\n\ndef d():\n    return 4\n"
    t.commit("Add a brand new function here", {"pkg/app.py": app})
    t.commit("Change only the vendored code", {"pkg/vendor/lib.py": "def vendored():\n    pass\n"})
    t.commit(
        "Touch four files at once",
        {
            "pkg/app.py": app + "\n",
            "pkg/util.py": "def helper():\n    return 4\n",
            "pkg/x.py": "x = 1\n",
            "pkg/y.py": "y = 1\n",
        },
    )
    kept_2 = t.commit(
        "Drop the unused c function", {"pkg/app.py": app.replace("def c", "def gone")}
    )
    t.commit("Make the helper Python two only", {"pkg/util.py": "def helper():\n    print 5\n"})
    head = t.git("rev-parse", "HEAD").strip()
    target = Target("tiny", "", head, include=("pkg/",), exclude=("pkg/vendor/",))

    questions, counts = build(GitRepo(t.path), target)

    assert list(counts.values()) == [10, 9, 8, 6, 5, 4, 3, 2]

    def parent(commit):
        return t.git("rev-parse", f"{commit}^").strip()

    assert questions == [
        {"commit": kept_1, "parent": parent(kept_1), "answers": ["pkg/app.py::a", "pkg/app.py::b"]},
        {"commit": kept_2, "parent": parent(kept_2), "answers": ["pkg/app.py::c"]},
    ]


def test_count_marks():
    marks = [
        {"number": 1, "mark": "fair", "marked_by": "Mahad"},
        {"number": 2, "mark": "unfair", "marked_by": "Mahad"},
        {"number": 3, "mark": "fair", "marked_by": "Mahad"},
        {"number": 4, "mark": "unfair", "marked_by": "Mahad"},
    ]
    counts = count_marks(marks)
    assert counts["unfair"] == 2
    assert counts["unfair_share"] == 0.5
    assert counts["unfair_numbers"] == [2, 4]
    assert counts["marked_by"] == ["Mahad"]


def test_count_marks_refuses_unmarked_questions():
    with pytest.raises(ValueError):
        count_marks([{"number": 1, "mark": None, "marked_by": None}])

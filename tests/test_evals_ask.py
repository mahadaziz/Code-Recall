from code_recall import store
from code_recall.ask import Answer, Citation
from code_recall.parse import parse_functions
from evals.ask import (
    blank_marks,
    check_marks,
    check_questions,
    cited_lines,
    needed_ranks,
    score,
    sheet_section,
    summarize,
)

SOURCE = """\
def open_session(app, request):
    cookie = request.cookies.get("session")
    return app.load_session(cookie)


class Request:
    @property
    def path(self):
        return self._path

    @path.setter
    def path(self, value):
        self._path = value
"""

OPEN, GETTER, SETTER = [
    store.StoredFunction(f.path, f.qualname, f.start, f.end, f.source, [])
    for f in parse_functions("app.py", SOURCE.encode("utf-8"))
]


def question(id, answerable=True, functions=("app.py::open_session",)):
    return {
        "id": id,
        "question": "Where is the session loaded?",
        "answerable": answerable,
        "functions": list(functions),
        "expected": "In open_session.",
    }


def test_check_questions_catches_typos_and_mismatches():
    known = {"app.py::open_session", "app.py::Request.path"}
    questions = [
        question(1),
        question(2, functions=["app.py::open_sesion"]),
        question(3, functions=[]),
        question(4, answerable=False),
        question(4, answerable=False, functions=[]),
    ]

    assert check_questions(questions, known) == [
        "question ids repeat",
        "#2: app.py::open_sesion isn't a function at the pinned commit",
        "#3 can be answered but lists no functions",
        "#4 can't be answered but lists functions",
    ]
    assert check_questions([question(1), question(2, False, [])], known) == []


def test_needed_ranks_gives_each_needed_function_its_rank_or_none():
    ranks = needed_ranks(
        ["app.py::open_session", "app.py::Request.path", "app.py::gone"], [GETTER, OPEN, SETTER]
    )
    # The getter and setter share an ID; the first one's rank counts.
    assert ranks == {"app.py::open_session": 2, "app.py::Request.path": 1, "app.py::gone": None}


def test_cited_lines_shows_the_line_and_its_neighbours_inside_the_function():
    assert cited_lines(Citation("app.py", 2), [OPEN]) == (
        "  1: def open_session(app, request):\n"
        '> 2:     cookie = request.cookies.get("session")\n'
        "  3:     return app.load_session(cookie)"
    )
    # Line 11 starts the setter, so line 10 (between the two) isn't shown.
    assert cited_lines(Citation("app.py", 11), [GETTER, SETTER]) == (
        "> 11:     @path.setter\n  12:     def path(self, value):"
    )


def test_the_sheet_shows_retrieval_the_answer_and_each_cited_line():
    q = question(7, functions=["app.py::open_session", "app.py::gone"])
    row = {"needed": {"app.py::open_session": 2, "app.py::gone": None}}
    answer = Answer(
        answerable=True,
        text="open_session reads the cookie.",
        citations=[Citation("app.py", 2)],
        dropped=[Citation("other.py", 5)],
        functions=[GETTER, OPEN],
        ollama={},
    )

    section = sheet_section(q, row, [GETTER, OPEN], answer)

    assert section.startswith("## #7 (answerable)\n\n**Question:** Where is the session loaded?")
    assert "**Answer key:** In open_session." in section
    assert "- app.py::open_session: retrieved at rank 2\n- app.py::gone: NOT retrieved" in section
    assert "1. app.py:7-9 Request.path\n2. app.py:1-3 open_session" in section
    assert "**Model answered:**\n\nopen_session reads the cookie." in section
    assert "- app.py:2 (open_session)\n\n```\n  1: def open_session(app, request):\n> 2:" in section
    assert "**Dropped by the code check, counted as unsupported:** other.py:5" in section


def test_the_sheet_says_a_crash_needs_no_mark():
    row = {"needed": {"app.py::open_session": None}, "error": "Ollama refused the request"}
    section = sheet_section(question(3), row, [GETTER], None)
    assert "**The run crashed:** Ollama refused the request" in section
    assert "Counts as wrong; no mark needed." in section


def row(id, answerable=True, answered=True, citations=(), dropped=(), needed=None, **extra):
    needed = {"app.py::open_session": 1} if needed is None else needed
    return {
        "id": id,
        "answerable": answerable,
        "needed": needed if answerable else {},
        "all_needed_retrieved": all(rank is not None for rank in needed.values()),
        "model_answered": answered,
        "citations": list(citations),
        "dropped_citations": list(dropped),
        "prompt_tokens": 1000,
        "chars_per_token": 3.5,
        "seconds": 10.0,
        **extra,
    }


def crashed(id, answerable=True):
    return {
        "id": id,
        "answerable": answerable,
        "needed": {"app.py::open_session": 1} if answerable else {},
        "all_needed_retrieved": True,
        "error": "boom",
        "seconds": 1.0,
    }


ROWS = [
    row(1, citations=["app.py:2", "app.py:3"]),
    row(2, citations=["app.py:1"], dropped=["x.py:9"], needed={"app.py::open_session": None}),
    row(3, answered=False, needed={"app.py::open_session": None}),  # refused an answerable one
    row(4, answerable=False, answered=False),  # refused correctly
    row(5, answerable=False, citations=["app.py:2"], prompt_tokens=4000, chars_per_token=3.1),
    crashed(6),
]


def test_summarize_counts_what_needs_no_person():
    assert summarize(ROWS) == {
        "questions": 6,
        "errors": 1,
        "answerable_questions": 4,
        "needed_functions": 4,
        "needed_functions_retrieved": 2,
        "answerable_with_all_needed_retrieved": 2,
        "answered_when_answerable": 2,
        "unanswerable_questions": 2,
        "refused_when_unanswerable": 1,
        "citations_kept": 4,
        "citations_dropped": 1,
        "answers_with_no_kept_citation": 0,
        "max_prompt_tokens": 4000,
        "chars_per_token_range": [3.1, 3.5],
        "mean_seconds": 10.0,
        "max_seconds": 10.0,
    }


def test_blank_marks_has_one_entry_per_run_question_and_kept_citation():
    marks = blank_marks(ROWS, "evals/results/x.json")
    assert marks["results_file"] == "evals/results/x.json"
    assert marks["marked_by"] == ""
    assert [m["id"] for m in marks["marks"]] == [1, 2, 3, 4, 5]  # not the crash
    assert marks["marks"][0] == {
        "id": 1,
        "verdict": "",
        "citations": {"app.py:2": "", "app.py:3": ""},
        "note": "",
    }


def filled_marks():
    marks = blank_marks(ROWS, "x")
    marks["marked_by"] = "Mahad"
    verdicts = {1: "correct", 2: "wrong", 3: "wrong", 4: "correct", 5: "partial"}
    support = {"app.py:2": "yes", "app.py:3": "no", "app.py:1": "no"}
    for m in marks["marks"]:
        m["verdict"] = verdicts[m["id"]]
        m["citations"] = {c: support[c] for c in m["citations"]}
    return marks


def test_check_marks_finds_missing_and_mismatched_marks():
    assert check_marks(ROWS, filled_marks()) == []

    marks = filled_marks()
    marks["marked_by"] = " "
    marks["marks"][0]["verdict"] = "mostly"
    marks["marks"][1]["citations"] = {"app.py:1": "maybe"}
    marks["marks"][2]["citations"] = {"app.py:5": "yes"}
    del marks["marks"][3]
    marks["marks"].append({"id": 6, "verdict": "wrong", "citations": {}, "note": ""})

    assert check_marks(ROWS, marks) == [
        "marked_by is empty",
        "#1: verdict must be correct, partial or wrong",
        "#2 app.py:1: mark yes or no",
        "#3: the marked citations aren't this run's citations",
        "#4 has no mark",
        "marks for questions that didn't run: [6]",
    ]


def test_score_keeps_correct_partial_and_wrong_apart():
    assert score(ROWS, filled_marks()) == {
        "answerable": {
            "questions": 4,
            "correct": 1,
            "partial": 0,
            "wrong": 3,
            "refused": 1,
            "crashed": 1,
        },
        "answerable_search_found_all_needed": {
            "questions": 2,
            "correct": 1,
            "partial": 0,
            "wrong": 1,
            "refused": 0,
            "crashed": 1,
        },
        "answerable_search_missed_some": {
            "questions": 2,
            "correct": 0,
            "partial": 0,
            "wrong": 2,
            "refused": 1,
            "crashed": 0,
        },
        "unanswerable": {
            "questions": 2,
            "correct": 1,
            "partial": 1,
            "wrong": 0,
            "refused": 1,
            "crashed": 0,
        },
        "citations": {
            "total": 5,
            "dropped_by_code_check": 1,
            "kept": 4,
            "marked_supported": 2,
            "marked_unsupported": 2,
        },
    }

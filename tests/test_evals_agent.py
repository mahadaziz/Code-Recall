from evals.agent import RUN_TWICE, SAMPLE_SIZE, TRIAL_SIZE, compare_runs, pick_questions

COMMITS = [f"c{i}" for i in range(383)]


def test_the_same_seed_picks_the_same_questions():
    assert pick_questions(COMMITS, seed=0) == pick_questions(COMMITS, seed=0)
    assert pick_questions(COMMITS, seed=0) != pick_questions(COMMITS, seed=1)


def test_the_trial_is_outside_the_sample_and_the_repeats_inside_it():
    picked = pick_questions(COMMITS)

    assert len(picked["sample"]) == len(set(picked["sample"])) == SAMPLE_SIZE
    assert len(picked["trial"]) == TRIAL_SIZE
    assert not set(picked["trial"]) & set(picked["sample"])
    assert picked["run_twice"] == picked["sample"][:RUN_TWICE]


def row(commit: str, setup: str, answer: list[str], recall: float, stop: str = "submitted"):
    return {
        "commit": commit,
        "setup": setup,
        "answer": answer,
        "recall@5": recall,
        "stop": stop,
        "tool_calls": ["search_code", "submit_answer"],
    }


def test_compare_runs_matches_rows_by_commit_and_setup():
    first = [
        row("c1", "search", ["a.py::f"], 1.0),
        row("c2", "search", ["a.py::g"], 0.0),
        row("c3", "search", ["a.py::h"], 1.0),  # only in the first run
        row("c1", "grep", [], 0.0, "repeated call"),
    ]
    second = [
        row("c2", "search", ["a.py::f"], 1.0),
        row("c1", "search", ["a.py::f"], 1.0),
        row("c1", "grep", [], 0.0, "repeated call"),
    ]

    repeat = compare_runs(first, second)

    assert set(repeat) == {"search", "grep"}
    search = repeat["search"]
    assert (search["runs"], search["same_answer"], search["same_stop"]) == (2, 1, 2)
    assert (search["first_recall@5"], search["second_recall@5"]) == (0.5, 1.0)
    assert search["second_minus_first"] == 0.5
    assert repeat["grep"]["same_answer"] == 1

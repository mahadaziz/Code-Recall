from evals.agent import RUN_TWICE, SAMPLE_SIZE, TRIAL_SIZE, pick_questions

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

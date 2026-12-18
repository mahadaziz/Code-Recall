"""Stage 6: score the agent on a fixed sample of questions.

    uv run python -m evals.agent flask --pick    pick the questions, once, before any run

--pick shuffles the test set with a fixed seed and takes:
- the first SAMPLE_SIZE questions, to score every setup on;
- the first RUN_TWICE of those, to run a second time and see how much results vary;
- the next TRIAL_SIZE questions, which are outside the sample, to try the model
  and the prompt on first. A change made after the trial is then never tuned on
  the questions that are scored.

It writes evals/testsets/<repo>-agent.json, with commit hashes only, and refuses
to replace it: the questions are chosen once, before any run.
"""

import argparse
import hashlib
import random
import sys

from evals.build import (
    ROOT,
    TARGETS,
    TESTSETS,
    load_questions,
    provenance,
    testset_path,
    write_json,
)

SEED = 0
SAMPLE_SIZE = 100
RUN_TWICE = 30
TRIAL_SIZE = 10


def pick_questions(commits: list[str], seed: int = SEED) -> dict[str, list[str]]:
    """Shuffle the commits with the seed and split off the sample, its repeats and the trial."""
    shuffled = random.Random(seed).sample(commits, len(commits))
    sample = shuffled[:SAMPLE_SIZE]
    return {
        "sample": sample,
        "run_twice": sample[:RUN_TWICE],
        "trial": shuffled[SAMPLE_SIZE : SAMPLE_SIZE + TRIAL_SIZE],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Score the agent on a sample of questions.")
    parser.add_argument("repo", choices=TARGETS)
    parser.add_argument("--pick", action="store_true", help="pick the questions, once")
    args = parser.parse_args()
    target = TARGETS[args.repo]
    command = "uv run python -m evals.agent " + " ".join(sys.argv[1:])

    if args.pick:
        path = TESTSETS / f"{target.name}-agent.json"
        if path.exists():
            sys.exit(f"{path.name} exists; the questions are picked once, before any run")
        testset = testset_path(target)
        picked = pick_questions([q["commit"] for q in load_questions(target)])
        write_json(
            path,
            {
                **provenance(command, target),
                "testset": testset.relative_to(ROOT).as_posix(),
                "testset_sha256": hashlib.sha256(testset.read_bytes()).hexdigest(),
                "seed": SEED,
                **picked,
            },
        )
        sizes = ", ".join(f"{len(commits)} {name}" for name, commits in picked.items())
        print(f"wrote {path.relative_to(ROOT).as_posix()}: {sizes}")
        return
    parser.error("nothing to do yet; use --pick")


if __name__ == "__main__":
    main()

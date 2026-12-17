"""Score search methods on a test set.

    uv run python -m evals.run flask

For each method, prints recall@5, mean reciprocal rank and 95th percentile search
time in three rows: all questions, questions that name a changed function, and
questions that don't. Saves the summary and every question's scores to
evals/results/<repo>-baselines.json.
"""

import argparse
import random
import re
import statistics
import sys
import time

from evals.baselines import grep_rank, query_words, random_rank
from evals.build import (
    RESULTS,
    TARGETS,
    ensure_clone,
    load_questions,
    provenance,
    subjects,
    write_json,
)
from evals.metrics import p95, recall_at_k, reciprocal_rank

K = 5
RANDOM_SEED = 0


def names_a_function(subject: str, answers: list[str]) -> bool:
    """True if a changed function's own name, over 3 characters long, appears as
    a whole word in the lowercased subject."""
    text = subject.lower()
    for answer in answers:
        name = answer.split("::")[1].split(".")[-1].lower()
        if len(name) > 3 and re.search(rf"\b{re.escape(name)}\b", text):
            return True
    return False


def summarize(rows: list[dict], method: str) -> dict:
    scores = [row[method] for row in rows]
    return {
        "questions": len(rows),
        "recall@5": statistics.mean(s["recall@5"] for s in scores),
        "mrr": statistics.mean(s["rr"] for s in scores),
        "p95_ms": p95([s["seconds"] for s in scores]) * 1000,
    }


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="Score search methods on a test set.")
    parser.add_argument("repo", choices=TARGETS)
    args = parser.parse_args()
    target = TARGETS[args.repo]
    repo = ensure_clone(target)
    subject_of = subjects(repo, target)

    rng = random.Random(RANDOM_SEED)
    methods = {
        "random": lambda functions, subject: random_rank(functions, rng),
        "grep": lambda functions, subject: grep_rank(functions, query_words(subject)),
    }

    rows = []
    functions_indexed = 0
    bodies = set()
    for q in load_questions(target):
        subject = subject_of[q["commit"]]
        functions = repo.functions_at(q["parent"], target.is_source)
        functions_indexed += len(functions)
        bodies.update(f.source for f in functions)
        relevant = set(q["answers"])
        # The builder found every answer in the parent, so search must see it too.
        assert relevant <= {f.id for f in functions}, q["commit"]

        row = {"commit": q["commit"], "names_a_function": names_a_function(subject, q["answers"])}
        for name, rank in methods.items():
            start = time.perf_counter()
            ranked = rank(functions, subject)
            seconds = time.perf_counter() - start
            ids = [f.id for f in ranked]
            row[name] = {
                "recall@5": recall_at_k(ids, relevant, K),
                "rr": reciprocal_rank(ids, relevant),
                "seconds": seconds,
            }
        rows.append(row)

    groups = {
        "all": rows,
        "names a function": [r for r in rows if r["names_a_function"]],
        "doesn't": [r for r in rows if not r["names_a_function"]],
    }
    summary = {m: {g: summarize(group, m) for g, group in groups.items()} for m in methods}

    print(f"{'method':8} {'questions':18} {'n':>5} {'recall@5':>9} {'MRR':>6} {'p95 ms':>7}")
    for method, by_group in summary.items():
        for group, s in by_group.items():
            print(
                f"{method:8} {group:18} {s['questions']:5} {s['recall@5']:9.1%}"
                f" {s['mrr']:6.3f} {s['p95_ms']:7.2f}"
            )
    print(f"\nfunctions indexed across all questions: {functions_indexed}")
    print(f"distinct function bodies: {len(bodies)}")
    print(f"files skipped because they don't parse: {len(repo.unparseable())}")

    command = "uv run python -m evals.run " + " ".join(sys.argv[1:])
    write_json(
        RESULTS / f"{target.name}-baselines.json",
        {
            **provenance(command, target),
            "k": K,
            "random_seed": RANDOM_SEED,
            "functions_indexed_across_all_questions": functions_indexed,
            "distinct_function_bodies": len(bodies),
            "files_skipped_unparseable": len(repo.unparseable()),
            "summary": summary,
            "per_question": rows,
        },
    )


if __name__ == "__main__":
    main()

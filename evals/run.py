"""Score search methods on a test set.

    docker compose up -d              # Postgres, for the index
    uv run python -m evals.run flask

Stores each question's parent commit in the index if it isn't there yet, and
embeds any function that has no vector yet (about 45 minutes on a laptop CPU
for Flask the first time; afterwards the vectors are reused). Then ranks the
functions at that commit with every method. Prints recall@5, mean
reciprocal rank and 95th percentile search time in three rows: all questions,
questions that name a changed function, and questions that don't. Then compares
pairs of methods with a paired bootstrap. Saves the summary and every question's
scores to evals/results/<repo>-search.json.

"combined" uses search.RRF_K. The "combined k=..." rows merge the same two
rankings with each k in FUSION_KS, to record every setting tried.

Search time covers one query on a commit that is already indexed. For BM25, the
word counts are built once per commit before the clock starts, as a server
would at startup. Vector search time includes embedding the question on the CPU,
and combined search time includes both searches. Vector search's database part,
without embedding the question, is also timed on its own.
"""

import argparse
import random
import re
import statistics
import sys
import time

import psycopg
from sentence_transformers import SentenceTransformer

from code_recall import embed, store
from code_recall.parse import Function
from code_recall.search import RRF_K, Bm25, combined_search, query_words, vector_search
from evals.baselines import grep_rank, random_rank
from evals.build import (
    RESULTS,
    TARGETS,
    ensure_clone,
    load_questions,
    provenance,
    subjects,
    write_json,
)
from evals.metrics import p95, paired_bootstrap, recall_at_k, reciprocal_rank

K = 5
RANDOM_SEED = 0
BOOTSTRAP_SEED = 0
BOOTSTRAP_RESAMPLES = 10_000
METHODS = ["random", "grep", "bm25", "vector", "combined"]
# Stage 3, round 2: every k tried for reciprocal rank fusion. Each merges the same
# BM25 and vector rankings, so they differ only in k.
FUSION_KS = [1, 5, 10, 20, 30, 60]
SWEEP = [f"combined k={k}" for k in FUSION_KS]
# Each pair (a, b) reports how much higher a's recall@5 is than b's.
COMPARISONS = [
    ("bm25", "grep"),
    ("vector", "bm25"),
    ("combined", "bm25"),
    ("combined", "vector"),
] + [(name, "bm25") for name in SWEEP]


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


def compare(rows: list[dict], a: str, b: str) -> dict:
    difference, low, high = paired_bootstrap(
        [row[a]["recall@5"] for row in rows],
        [row[b]["recall@5"] for row in rows],
        BOOTSTRAP_RESAMPLES,
        BOOTSTRAP_SEED,
    )
    return {"recall@5_difference": difference, "interval_low": low, "interval_high": high}


def score(ranked: list, relevant: set[str], seconds: float) -> dict:
    ids = [item.id for item in ranked]
    return {
        "recall@5": recall_at_k(ids, relevant, K),
        "rr": reciprocal_rank(ids, relevant),
        "seconds": seconds,
    }


def score_question(
    subject: str,
    relevant: set[str],
    functions: list[Function],
    stored: list[store.StoredFunction],
    rng: random.Random,
    conn: psycopg.Connection,
    parent: str,
    model: SentenceTransformer,
) -> dict:
    """Rank the parent commit's functions with every method and score each ranking."""
    bm25 = Bm25(stored)
    database_seconds = []

    def vector():
        query_vector = embed.embed_query(model, subject)
        # The database part alone, without embedding the question. Stage 3 kept exact
        # search, with no approximate index, unless this part turns out to be slow.
        start = time.perf_counter()
        hits = vector_search(conn, parent, query_vector, embed.REVISION)
        database_seconds.append(time.perf_counter() - start)
        return hits

    # Each method ranks every function at the parent commit, best first.
    methods = {
        "random": lambda: random_rank(functions, rng),
        "grep": lambda: grep_rank(functions, query_words(subject)),
        "bm25": lambda: bm25.search(subject),
        "vector": vector,
        "combined": lambda: combined_search(bm25.search(subject), vector()),
    }
    assert list(methods) == METHODS
    scores = {}
    ranked_by = {}
    for name, search in methods.items():
        start = time.perf_counter()
        ranked = search()
        seconds = time.perf_counter() - start
        ranked_by[name] = ranked
        scores[name] = score(ranked, relevant, seconds)
    # The vector method's own call came first; combined search calls vector() again.
    scores["vector"]["database_seconds"] = database_seconds[0]

    # The k sweep reuses this question's BM25 and vector rankings, so its time is
    # theirs plus the merge.
    for k, name in zip(FUSION_KS, SWEEP):
        start = time.perf_counter()
        ranked = combined_search(ranked_by["bm25"], ranked_by["vector"], k)
        merge_seconds = time.perf_counter() - start
        seconds = scores["bm25"]["seconds"] + scores["vector"]["seconds"] + merge_seconds
        scores[name] = score(ranked, relevant, seconds)
    return scores


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="Score search methods on a test set.")
    parser.add_argument("repo", choices=TARGETS)
    args = parser.parse_args()
    target = TARGETS[args.repo]
    repo = ensure_clone(target)
    subject_of = subjects(repo, target)
    conn = store.connect()
    model = embed.load_model()
    rng = random.Random(RANDOM_SEED)

    questions = load_questions(target)
    rows = []
    functions_indexed = 0
    bodies = set()
    new_bodies = 0
    new_vectors = 0
    checked_sources = set()
    for number, q in enumerate(questions, 1):
        subject = subject_of[q["commit"]]
        parent = q["parent"]
        functions = repo.functions_at(parent, target.is_source)
        functions_indexed += len(functions)
        bodies.update(f.source for f in functions)
        relevant = set(q["answers"])
        # The builder found every answer in the parent, so search must see it too.
        assert relevant <= {f.id for f in functions}, q["commit"]

        if not store.is_indexed(conn, parent):
            new_bodies += store.index_commit(conn, parent, functions)
        new_vectors += embed.embed_missing(conn, model)
        stored = store.load_functions(conn, parent)
        # The index must hold what git holds: the same functions in the same order,
        # with the same line ranges and source text, and tokens from the current
        # code_tokens(). The server shows the lines and source, so they must be right.
        assert [(s.id, s.start, s.end, s.source) for s in stored] == [
            (f.id, f.start, f.end, f.source) for f in functions
        ], parent
        for f, s in zip(functions, stored):
            if f.source not in checked_sources:
                assert s.tokens == store.code_tokens(f.source), "stale tokens: drop the tables"
                checked_sources.add(f.source)

        row = {"commit": q["commit"], "names_a_function": names_a_function(subject, q["answers"])}
        row.update(score_question(subject, relevant, functions, stored, rng, conn, parent, model))
        rows.append(row)
        if number % 50 == 0:
            print(f"{number} of {len(questions)} questions scored", file=sys.stderr)

    groups = {
        "all": rows,
        "names a function": [r for r in rows if r["names_a_function"]],
        "doesn't": [r for r in rows if not r["names_a_function"]],
    }
    summary = {m: {g: summarize(group, m) for g, group in groups.items()} for m in METHODS + SWEEP}
    vector_database_p95_ms = p95([row["vector"]["database_seconds"] for row in rows]) * 1000
    comparisons = {
        f"{a} - {b}": {g: compare(group, a, b) for g, group in groups.items()}
        for a, b in COMPARISONS
    }
    function_rows, distinct_bodies = conn.execute(
        "SELECT count(*), count(DISTINCT body_hash) FROM functions WHERE commit_hash = ANY(%s)",
        ([q["parent"] for q in questions],),
    ).fetchone()

    print(f"{'method':14} {'questions':18} {'n':>5} {'recall@5':>9} {'MRR':>6} {'p95 ms':>7}")
    for method, by_group in summary.items():
        for group, s in by_group.items():
            print(
                f"{method:14} {group:18} {s['questions']:5} {s['recall@5']:9.1%}"
                f" {s['mrr']:6.3f} {s['p95_ms']:7.2f}"
            )
    print(f"vector search, database part alone: p95 {vector_database_p95_ms:.2f} ms")
    print(f"\nrecall@5 difference, 95% interval ({BOOTSTRAP_RESAMPLES:,} paired resamples)")
    for pair, by_group in comparisons.items():
        for group, c in by_group.items():
            print(
                f"{pair:21} {group:18} {c['recall@5_difference'] * 100:+6.1f} points"
                f"  [{c['interval_low'] * 100:+.1f}, {c['interval_high'] * 100:+.1f}]"
            )
    print(f"\nfunctions indexed across all questions: {functions_indexed}")
    print(f"distinct function bodies: {len(bodies)}")
    print(f"index rows for these commits: {function_rows} functions, {distinct_bodies} bodies")
    print(f"bodies stored by this run: {new_bodies}")
    print(f"functions embedded by this run: {new_vectors}")
    print(f"files skipped because they don't parse: {len(repo.unparseable())}")

    command = "uv run python -m evals.run " + " ".join(sys.argv[1:])
    write_json(
        RESULTS / f"{target.name}-search.json",
        {
            **provenance(command, target, embed.REVISION),
            "k": K,
            "combined_rrf_k": RRF_K,
            "fusion_ks_tried": FUSION_KS,
            "random_seed": RANDOM_SEED,
            "bootstrap_seed": BOOTSTRAP_SEED,
            "bootstrap_resamples": BOOTSTRAP_RESAMPLES,
            "functions_indexed_across_all_questions": functions_indexed,
            "distinct_function_bodies": len(bodies),
            "index_function_rows": function_rows,
            "index_distinct_bodies": distinct_bodies,
            "functions_embedded_by_this_run": new_vectors,
            "embedded_text_format": embed.TEXT_FORMAT,
            "max_tokens_embedded": embed.MAX_TOKENS,
            "files_skipped_unparseable": len(repo.unparseable()),
            "vector_database_p95_ms": vector_database_p95_ms,
            "summary": summary,
            "comparisons": comparisons,
            "per_question": rows,
        },
    )


if __name__ == "__main__":
    main()

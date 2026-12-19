"""Stage 6: score the agent on a fixed sample of questions.

    uv run python -m evals.agent flask --pick                                   pick the questions, once
    uv run python -m evals.agent flask --run trial --model llama3.1-agent:8b    try the model first
    uv run python -m evals.agent flask --run sample --model llama3.1-agent:8b   score the agent

llama3.1-agent:8b is llama3.1:8b with a template that keeps the tool list on
every turn. Create it once with:

    ollama create llama3.1-agent:8b -f evals/llama3.1-agent.Modelfile

--pick shuffles the test set with a fixed seed and takes:
- the first SAMPLE_SIZE questions, to score every setup on;
- the first RUN_TWICE of those, to run a second time and see how much results vary;
- the next TRIAL_SIZE questions, which are outside the sample, to try the model
  and the prompt on first. A change made after the trial is then never tuned on
  the questions that are scored.
It writes evals/testsets/<repo>-agent.json, with commit hashes only, and refuses
to replace it: the questions are chosen once, before any run.

--run runs every setup in agent.SETUPS on each question of one group (trial,
sample or run_twice), in the picked order. The question is the commit's subject
line. The agent searches the parent commit through an MCP client, connected in
memory to the same server `code-recall serve` runs, started on that commit. A
run that ends without a submitted answer scores 0, and so does a crash.

A run writes:
- evals/results/<repo>-agent-<group>-<model>.json, committed: the settings, a
  summary per setup in three rows (all questions, questions that name a changed
  function, and questions that don't), single search on the same questions
  (combined, and BM25, the strongest baseline) from <repo>-search.json, paired
  bootstrap comparisons, and one row per run. No code and no subject text.
- data/traces/<repo>-agent-<group>-<model>/<commit>-<setup>.json: each run's
  whole conversation, for reading failures. Not committed.

--run run_twice runs the first RUN_TWICE questions of the sample a second time
and compares them with the first run, from <repo>-agent-sample-<model>.json: how
often each setup gave the same answer, and recall@5 both times.

An interrupted --run can be started again: a run whose trace was made by the same
code-recall commit, with no uncommitted changes, and the same model is reused.
"""

import argparse
import hashlib
import json
import random
import shlex
import statistics
import sys
import time
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import anyio
from mcp import Client

from code_recall import embed, store
from code_recall.agent import (
    CONTEXT_TOKENS,
    MAX_CALLS,
    MAX_REPLY_TOKENS,
    SETUPS,
    AgentRun,
    Reply,
    connect_tools,
    ollama_tool_chat,
    run_agent,
)
from code_recall.gitsource import GitRepo
from code_recall.search import commit_search, read_only_connection
from code_recall.server import create_server
from code_recall.store import StoredFunction
from evals.ask import model_digest, ollama_get
from evals.build import (
    DATA,
    RESULTS,
    ROOT,
    TARGETS,
    TESTSETS,
    Target,
    load_questions,
    provenance,
    subjects,
    testset_path,
    write_json,
)
from evals.metrics import p95, paired_bootstrap, recall_at_k, reciprocal_rank
from evals.run import BOOTSTRAP_RESAMPLES, BOOTSTRAP_SEED, K, names_a_function

SEED = 0
SAMPLE_SIZE = 100
RUN_TWICE = 30
TRIAL_SIZE = 10
GROUPS = ["trial", "sample", "run_twice"]
TRACES = DATA / "traces"
# Single search on the same questions: ours, and the strongest baseline.
SINGLE = ["combined", "bm25"]
# Each pair (a, b) reports how much higher a's recall@5 is than b's.
COMPARISONS = [(setup, single) for setup in SETUPS for single in SINGLE] + [
    ("search", "grep"),
    ("both", "grep"),
    ("both", "search"),
]


def pick_questions(commits: list[str], seed: int = SEED) -> dict[str, list[str]]:
    """Shuffle the commits with the seed and split off the sample, its repeats and the trial."""
    shuffled = random.Random(seed).sample(commits, len(commits))
    sample = shuffled[:SAMPLE_SIZE]
    return {
        "sample": sample,
        "run_twice": sample[:RUN_TWICE],
        "trial": shuffled[SAMPLE_SIZE : SAMPLE_SIZE + TRIAL_SIZE],
    }


def pick(target: Target, command: str) -> None:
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


def score_run(
    commit: str, setup: str, relevant: set[str], run: AgentRun, error: str | None, seconds: float
) -> dict:
    """One run's row in the results: what it found and what it cost. No code or question text.

    tool_calls lists every call that ran, submit_answer included, from the
    conversation, so a run that crashed still shows the calls it made. A crashed
    run's tool errors aren't known, so they are None.
    """
    ids = [pick.id for pick in run.answer] if run.answer else []
    return {
        "commit": commit,
        "setup": setup,
        "stop": run.stop,
        "answer": ids,
        "recall@5": recall_at_k(ids, relevant, K),
        "rr": reciprocal_rank(ids, relevant),
        "tool_calls": [m["name"] for m in run.messages if m["role"] == "tool"],
        "tool_errors": None if error else sum(result.is_error for _, result in run.calls),
        "replies": len(run.replies),
        "prompt_tokens": sum(reply.prompt_tokens for reply in run.replies),
        "output_tokens": sum(reply.output_tokens for reply in run.replies),
        "conversation_chars": sum(len(m["content"]) for m in run.messages),
        "seconds": round(seconds, 1),
        "error": error,
    }


async def run_one(
    question: str,
    client: Client,
    functions: list[StoredFunction],
    setup: str,
    chat,
) -> tuple[AgentRun, str | None, float]:
    """Run the agent once. Returns the run, the crash message (None if it didn't crash)
    and the seconds it took. A crashed run keeps the conversation up to the crash."""
    tools, call_tool = await connect_tools(client, functions, SETUPS[setup])
    seen = {"messages": [], "replies": []}

    def chat_and_keep(messages: list[dict], tools: list[dict]) -> Reply:
        seen["messages"] = messages
        reply = chat(messages, tools)
        seen["replies"].append(reply)
        return reply

    start = time.perf_counter()
    try:
        run = await run_agent(question, tools, call_tool, chat_and_keep)
        error = None
    except Exception as e:  # noqa: BLE001 - any crash counts as a wrong answer, and is reported
        run = AgentRun(stop="crash", messages=seen["messages"], replies=seen["replies"])
        error = f"{type(e).__name__}: {e}"
    return run, error, time.perf_counter() - start


def reusable(path: Path, meta: dict) -> dict | None:
    """A saved trace that this run can reuse, or None."""
    if not path.exists() or meta["code_recall_uncommitted_changes"]:
        return None
    saved = json.loads(path.read_text(encoding="utf-8"))
    same = ["code_recall_commit", "code_recall_uncommitted_changes", "answer_model_digest"]
    return saved if all(saved[key] == meta[key] for key in same) else None


def mean(values: list[float]) -> float | None:
    return statistics.mean(values) if values else None


def summarize(rows: list[dict]) -> dict:
    """One setup's runs on one group of questions."""
    return {
        "runs": len(rows),
        "recall@5": mean([r["recall@5"] for r in rows]),
        "mrr": mean([r["rr"] for r in rows]),
        "stops": dict(Counter(r["stop"] for r in rows)),
        "mean_tool_calls": mean([len(r["tool_calls"]) for r in rows]),
        "tool_errors": sum(r["tool_errors"] or 0 for r in rows),
        "mean_prompt_tokens": mean([r["prompt_tokens"] for r in rows]),
        "mean_output_tokens": mean([r["output_tokens"] for r in rows]),
        "mean_seconds": mean([r["seconds"] for r in rows]),
        "p95_seconds": p95([r["seconds"] for r in rows]) if rows else None,
    }


def summarize_single(singles: list[dict]) -> dict:
    """Single search on the same questions, from the search results file."""
    return {
        method: {
            "questions": len(singles),
            "recall@5": mean([s[method]["recall@5"] for s in singles]),
            "mrr": mean([s[method]["rr"] for s in singles]),
        }
        for method in SINGLE
    }


def recall_by_question(rows: list[dict], singles: list[dict], name: str) -> list[float]:
    """recall@5 per question, in question order, for a setup or a single-search method."""
    if name in SETUPS:
        return [r["recall@5"] for r in rows if r["setup"] == name]
    return [s[name]["recall@5"] for s in singles]


def compare_runs(first: list[dict], second: list[dict]) -> dict:
    """The same questions run twice, per setup: how many runs gave the same answer,
    stop and tool calls, and recall@5 both times. Rows are matched by commit and setup;
    every second-run row needs a first-run row."""
    first_of = {(r["commit"], r["setup"]): r for r in first}
    out = {}
    for setup in SETUPS:
        pairs = [(first_of[(r["commit"], setup)], r) for r in second if r["setup"] == setup]
        if not pairs:
            continue
        first_recall = [a["recall@5"] for a, _ in pairs]
        second_recall = [b["recall@5"] for _, b in pairs]
        difference, low, high = paired_bootstrap(
            second_recall, first_recall, BOOTSTRAP_RESAMPLES, BOOTSTRAP_SEED
        )
        out[setup] = {
            "runs": len(pairs),
            "same_answer": sum(a["answer"] == b["answer"] for a, b in pairs),
            "same_stop": sum(a["stop"] == b["stop"] for a, b in pairs),
            "same_tool_calls": sum(a["tool_calls"] == b["tool_calls"] for a, b in pairs),
            "first_recall@5": mean(first_recall),
            "second_recall@5": mean(second_recall),
            "second_minus_first": difference,
            "interval_low": low,
            "interval_high": high,
        }
    return out


async def run_group(target: Target, group: str, model: str, command: str) -> None:
    picked = json.loads((TESTSETS / f"{target.name}-agent.json").read_text(encoding="utf-8"))
    by_commit = {q["commit"]: q for q in load_questions(target)}
    questions = [by_commit[commit] for commit in picked[group]]
    subject_of = subjects(GitRepo(target.clone), target)
    search_file = RESULTS / f"{target.name}-search.json"
    search_results = json.loads(search_file.read_text(encoding="utf-8"))
    single_of = {row["commit"]: row for row in search_results["per_question"]}

    name = f"{target.name}-agent-{group}-{model.replace(':', '-')}"
    meta = provenance(command, target, embed.REVISION) | {
        "answer_model": model,
        "answer_model_digest": model_digest(model),
        "ollama_version": ollama_get("/api/version")["version"],
        "group": group,
        "questions_file": f"evals/testsets/{target.name}-agent.json",
        "setups": SETUPS,
        "max_calls": MAX_CALLS,
        "context_tokens": CONTEXT_TOKENS,
        "max_reply_tokens": MAX_REPLY_TOKENS,
        "temperature": 0,
        "seed": 0,
        "single_search_file": search_file.relative_to(ROOT).as_posix(),
        "single_search_code_recall_commit": search_results["code_recall_commit"],
    }
    first = None
    if group == "run_twice":
        first_file = RESULTS / f"{target.name}-agent-sample-{model.replace(':', '-')}.json"
        if not first_file.exists():
            sys.exit(f"{first_file} is missing. Run --run sample --model {model} first.")
        first = json.loads(first_file.read_text(encoding="utf-8"))
        if first["answer_model_digest"] != meta["answer_model_digest"]:
            sys.exit(f"{first_file} was made with a different build of {model}.")
        meta["first_run_file"] = first_file.relative_to(ROOT).as_posix()
        meta["first_run_code_recall_commit"] = first["code_recall_commit"]

    conn = read_only_connection()
    embedder = embed.load_model()
    chat = ollama_tool_chat(model)
    # Load the model before timing any run, with the settings every run uses.
    start = time.perf_counter()
    chat([{"role": "user", "content": "Say hi."}], [])
    meta["model_load_seconds"] = round(time.perf_counter() - start, 1)

    rows = []
    for number, q in enumerate(questions, 1):
        parent = q["parent"]
        if not store.is_indexed(conn, parent):
            sys.exit(f"{parent} isn't indexed. Run: uv run python -m evals.run {target.name}")
        functions = store.load_functions(conn, parent)
        search = commit_search(conn, parent, functions, embedder)
        server = create_server(target.clone.name, parent, functions, search)
        subject = subject_of[q["commit"]]
        names = names_a_function(subject, q["answers"])
        async with Client(server) as client:
            for setup in SETUPS:
                path = TRACES / name / f"{q['commit']}-{setup}.json"
                saved = reusable(path, meta)
                if saved:
                    rows.append(saved["row"])
                    continue
                run, error, seconds = await run_one(subject, client, functions, setup, chat)
                row = score_run(q["commit"], setup, set(q["answers"]), run, error, seconds)
                row["names_a_function"] = names
                rows.append(row)
                write_json(
                    path,
                    {
                        **meta,
                        "question": subject,
                        "right_answers": q["answers"],
                        "row": row,
                        "messages": run.messages,
                        "replies": [asdict(reply) for reply in run.replies],
                    },
                )
                print(
                    f"{number:3}/{len(questions)} {q['commit'][:10]} {setup:6} {run.stop:13}"
                    f" recall@5 {row['recall@5']:.2f}  calls {len(row['tool_calls'])}"
                    f"  {row['seconds']:.0f} s" + (f"  {error}" if error else "")
                )

    commits = [q["commit"] for q in questions]
    singles = [single_of[commit] for commit in commits]
    named = {
        q["commit"] for q in questions if names_a_function(subject_of[q["commit"]], q["answers"])
    }
    groups = {
        "all": set(commits),
        "names a function": named,
        "doesn't": set(commits) - named,
    }
    summary, single, comparisons = {}, {}, {}
    for label, members in groups.items():
        group_rows = [r for r in rows if r["commit"] in members]
        group_singles = [s for s in singles if s["commit"] in members]
        summary[label] = {
            setup: summarize([r for r in group_rows if r["setup"] == setup]) for setup in SETUPS
        }
        single[label] = summarize_single(group_singles)
        if not group_singles:
            continue
        comparisons[label] = {}
        for a, b in COMPARISONS:
            difference, low, high = paired_bootstrap(
                recall_by_question(group_rows, group_singles, a),
                recall_by_question(group_rows, group_singles, b),
                BOOTSTRAP_RESAMPLES,
                BOOTSTRAP_SEED,
            )
            comparisons[label][f"{a} - {b}"] = {
                "recall@5_difference": difference,
                "interval_low": low,
                "interval_high": high,
            }

    results = {
        **meta,
        "summary": summary,
        "single_search": single,
        "comparisons": comparisons,
    }
    if first:
        results["repeat"] = compare_runs(first["per_run"], rows)
    write_json(RESULTS / f"{name}.json", results | {"per_run": rows})
    print(
        f"\n{'':8} {'questions':18} {'n':>4} {'recall@5':>9} {'MRR':>6} {'calls':>6} {'mean s':>7}"
    )
    for label in groups:
        for setup, s in summary[label].items():
            if s["runs"]:
                print(
                    f"{setup:8} {label:18} {s['runs']:4} {s['recall@5']:9.1%} {s['mrr']:6.3f}"
                    f" {s['mean_tool_calls']:6.1f} {s['mean_seconds']:7.1f}   {s['stops']}"
                )
        for method, s in single[label].items():
            if s["questions"]:
                print(
                    f"{method:8} {label:18} {s['questions']:4} {s['recall@5']:9.1%} {s['mrr']:6.3f}"
                )
    print(f"\nrecall@5 difference, 95% interval ({BOOTSTRAP_RESAMPLES:,} paired resamples)")
    for label, by_pair in comparisons.items():
        for pair, c in by_pair.items():
            print(
                f"{pair:18} {label:18} {c['recall@5_difference'] * 100:+6.1f} points"
                f"  [{c['interval_low'] * 100:+.1f}, {c['interval_high'] * 100:+.1f}]"
            )
    if first:
        print("\nSecond run against the first, on the same questions")
        for setup, c in results["repeat"].items():
            print(
                f"{setup:8} same answer {c['same_answer']}/{c['runs']}"
                f"  same stop {c['same_stop']}/{c['runs']}"
                f"  recall@5 {c['first_recall@5']:.1%} then {c['second_recall@5']:.1%}"
                f"  difference {c['second_minus_first'] * 100:+.1f} points"
                f"  [{c['interval_low'] * 100:+.1f}, {c['interval_high'] * 100:+.1f}]"
            )


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="Score the agent on a sample of questions.")
    parser.add_argument("repo", choices=TARGETS)
    parser.add_argument("--pick", action="store_true", help="pick the questions, once")
    parser.add_argument("--run", choices=GROUPS, help="run every setup on a group of questions")
    parser.add_argument("--model", help="Ollama model, such as llama3.1-agent:8b")
    args = parser.parse_args()
    target = TARGETS[args.repo]
    command = "uv run python -m evals.agent " + shlex.join(sys.argv[1:])
    if args.pick:
        pick(target, command)
    elif args.run and args.model:
        anyio.run(run_group, target, args.run, args.model, command)
    else:
        parser.error("use --pick, or --run with --model")


if __name__ == "__main__":
    main()

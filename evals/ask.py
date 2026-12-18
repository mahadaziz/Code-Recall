"""Run `code-recall ask` over a file of questions, then score a person's marks.

    uv run python -m evals.ask evals/testsets/flask-ask.json --model llama3.1:8b
    uv run python -m evals.ask evals/testsets/flask-ask.json --model llama3.1:8b --score

A question file lists, for each question: the question, whether the repo can
answer it, the functions an answer needs (path::qualname; none if it can't be
answered) and the expected answer in the writer's own words. Every listed
function must exist at the target's pinned commit, so a typo can't pass for a
search miss.

A run writes four files, named after the question file and the model:

- evals/results/<name>.json, which is committed. Per question: the functions
  retrieved, the rank of each needed function (null if search missed it),
  whether the model answered or refused, its citations and the code check, the
  prompt's length in characters and in tokens as Ollama counted them, and times.
  Ollama is told to fail rather than cut a prompt that doesn't fit. If one were
  cut anyway, its characters per token would stand out from the others.
- data/ask/<name>.json: the same plus each answer's text, which quotes the
  target repo's code. data/ isn't committed.
- data/ask/<name>-sheet.md, to read while marking: each question, its answer
  key, what search found, the answer, and every cited line with its neighbours.
- evals/results/<name>-marks.json: blank marks for a person to fill in. A run
  never replaces it once it exists.

--score checks that the marks are complete and match the run, then adds the
counts to the results file: correct, partial and wrong kept apart (only
"correct" counts as correct), citations marked as supported, and answers split
by whether search found every needed function, so a wrong answer can be traced
to search or to the model. A question whose run crashed counts as wrong.
"""

import argparse
import json
import shlex
import sys
import time
import urllib.request
from datetime import UTC, datetime
from pathlib import Path

from code_recall import embed
from code_recall.ask import (
    CONTEXT_TOKENS,
    MAX_ANSWER_TOKENS,
    OLLAMA,
    SYSTEM,
    TOP_K,
    Answer,
    Citation,
    ask,
    build_prompt,
    cited_function,
    ollama_chat,
    retrieve,
)
from code_recall.search import open_commit
from code_recall.store import StoredFunction
from evals.build import DATA, RESULTS, ROOT, TARGETS, provenance, write_json

NANOSECONDS = 1e9
VERDICTS = ("correct", "partial", "wrong")
SUPPORTS = ("yes", "no")
HOW_TO_MARK = (
    'verdict: "correct", "partial" or "wrong". For a question the repo can\'t answer,'
    ' "correct" means the model said so without making up an answer.'
    ' citations: "yes" if the cited line supports the claim it is cited for, "no" if not.'
    " Citations the code check dropped already count as unsupported. note is optional."
)


def ollama_get(path: str) -> dict:
    with urllib.request.urlopen(f"{OLLAMA}{path}", timeout=30) as response:
        return json.load(response)


def model_digest(model: str) -> str:
    """The digest of the model in Ollama, which pins its exact weights."""
    for m in ollama_get("/api/tags")["models"]:
        if m["name"] == model:
            return m["digest"]
    sys.exit(f"{model} isn't pulled. Run: ollama pull {model}")


def run_name(questions: Path, model: str) -> str:
    return f"{questions.stem}-{model.replace(':', '-')}"


def check_questions(questions: list[dict], known_ids: set[str]) -> list[str]:
    """Problems with a question file; empty if there are none."""
    problems = []
    ids = [q["id"] for q in questions]
    if len(set(ids)) != len(ids):
        problems.append("question ids repeat")
    for q in questions:
        if q["answerable"] and not q["functions"]:
            problems.append(f"#{q['id']} can be answered but lists no functions")
        if not q["answerable"] and q["functions"]:
            problems.append(f"#{q['id']} can't be answered but lists functions")
        for function_id in q["functions"]:
            if function_id not in known_ids:
                problems.append(f"#{q['id']}: {function_id} isn't a function at the pinned commit")
    return problems


def needed_ranks(needed: list[str], retrieved: list[StoredFunction]) -> dict[str, int | None]:
    """Each needed function's rank among the retrieved ones (1 is best), None if it
    wasn't retrieved. Definitions that share an ID count at the first one's rank."""
    ids = [f.id for f in retrieved]
    return {i: ids.index(i) + 1 if i in ids else None for i in needed}


def cited_lines(citation: Citation, functions: list[StoredFunction]) -> str:
    """The cited line, marked with >, and the lines either side of it in the same function."""
    f = cited_function(citation, functions)
    lines = f.source.split("\n")
    shown = []
    for n in range(max(f.start, citation.line - 1), min(f.end, citation.line + 1) + 1):
        mark = ">" if n == citation.line else " "
        shown.append(f"{mark} {n}: {lines[n - f.start]}")
    return "\n".join(shown)


def sheet_section(
    q: dict, row: dict, retrieved: list[StoredFunction], answer: Answer | None
) -> str:
    """One question's part of the marking sheet, in Markdown."""
    kind = "answerable" if q["answerable"] else "the repo can't answer this"
    out = [f"## #{q['id']} ({kind})", "", f"**Question:** {q['question']}", ""]
    out += [f"**Answer key:** {q['expected']}", ""]
    if q["functions"]:
        out.append("**Needed functions:**")
        for function_id, rank in row["needed"].items():
            found = f"retrieved at rank {rank}" if rank else "NOT retrieved"
            out.append(f"- {function_id}: {found}")
        out.append("")
    out.append("**Retrieved:**")
    out += [f"{i}. {f.path}:{f.start}-{f.end} {f.qualname}" for i, f in enumerate(retrieved, 1)]
    out.append("")
    if answer is None:
        out += [f"**The run crashed:** {row['error']}", "", "Counts as wrong; no mark needed.", ""]
        return "\n".join(out)
    said = "answered" if answer.answerable else "refused: said the functions don't answer this"
    out += [f"**Model {said}:**", "", answer.text, ""]
    if answer.citations:
        out.append("**Citations to mark:**")
        for c in answer.citations:
            out += ["", f"- {c} ({cited_function(c, retrieved).qualname})", "", "```"]
            out += [cited_lines(c, retrieved), "```"]
        out.append("")
    else:
        out += ["**No citations to mark.**", ""]
    if answer.dropped:
        dropped = ", ".join(str(c) for c in answer.dropped)
        out += [f"**Dropped by the code check, counted as unsupported:** {dropped}", ""]
    return "\n".join(out)


def blank_marks(rows: list[dict], results_file: str) -> dict:
    """Marks to fill in: one entry per question that ran, one per citation the check kept."""
    return {
        "results_file": results_file,
        "marked_by": "",
        "how_to_mark": HOW_TO_MARK,
        "marks": [
            {"id": r["id"], "verdict": "", "citations": {c: "" for c in r["citations"]}, "note": ""}
            for r in rows
            if "error" not in r
        ],
    }


def summarize(rows: list[dict]) -> dict:
    """What a run can count without a person: retrieval, refusals, the citation check, sizes."""
    answerable = [r for r in rows if r["answerable"]]
    unanswerable = [r for r in rows if not r["answerable"]]
    ran = [r for r in rows if "error" not in r]
    ratios = [r["chars_per_token"] for r in ran if r["chars_per_token"] is not None]
    return {
        "questions": len(rows),
        "errors": len(rows) - len(ran),
        "answerable_questions": len(answerable),
        "needed_functions": sum(len(r["needed"]) for r in answerable),
        "needed_functions_retrieved": sum(
            rank is not None for r in answerable for rank in r["needed"].values()
        ),
        "answerable_with_all_needed_retrieved": sum(r["all_needed_retrieved"] for r in answerable),
        "answered_when_answerable": sum(r.get("model_answered") is True for r in answerable),
        "unanswerable_questions": len(unanswerable),
        "refused_when_unanswerable": sum(r.get("model_answered") is False for r in unanswerable),
        "citations_kept": sum(len(r["citations"]) for r in ran),
        "citations_dropped": sum(len(r["dropped_citations"]) for r in ran),
        "answers_with_no_kept_citation": sum(
            r["model_answered"] and not r["citations"] for r in ran
        ),
        "max_prompt_tokens": max((r["prompt_tokens"] or 0 for r in ran), default=None),
        "chars_per_token_range": [min(ratios), max(ratios)] if ratios else None,
        "mean_seconds": round(sum(r["seconds"] for r in ran) / len(ran), 1) if ran else None,
        "max_seconds": max((r["seconds"] for r in ran), default=None),
    }


def check_marks(rows: list[dict], marks: dict) -> list[str]:
    """Problems with a marks file for this run; empty if there are none."""
    problems = []
    if not marks["marked_by"].strip():
        problems.append("marked_by is empty")
    by_id = {m["id"]: m for m in marks["marks"]}
    ran = [r for r in rows if "error" not in r]
    for r in ran:
        m = by_id.get(r["id"])
        if m is None:
            problems.append(f"#{r['id']} has no mark")
            continue
        if m["verdict"] not in VERDICTS:
            problems.append(f"#{r['id']}: verdict must be correct, partial or wrong")
        if set(m["citations"]) != set(r["citations"]):
            problems.append(f"#{r['id']}: the marked citations aren't this run's citations")
        for citation, support in m["citations"].items():
            if support not in SUPPORTS:
                problems.append(f"#{r['id']} {citation}: mark yes or no")
    extra = set(by_id) - {r["id"] for r in ran}
    if extra:
        problems.append(f"marks for questions that didn't run: {sorted(extra)}")
    return problems


def count_verdicts(rows: list[dict], verdict_of: dict) -> dict:
    """Correct, partial and wrong, kept apart. A crash counts as wrong."""
    counts = {"questions": len(rows), "correct": 0, "partial": 0, "wrong": 0}
    counts |= {"refused": 0, "crashed": 0}
    for r in rows:
        if "error" in r:
            counts["wrong"] += 1
            counts["crashed"] += 1
        else:
            counts[verdict_of[r["id"]]] += 1
            counts["refused"] += r["model_answered"] is False
    return counts


def score(rows: list[dict], marks: dict) -> dict:
    """The counts that need a person's marks. Call check_marks first."""
    verdict_of = {m["id"]: m["verdict"] for m in marks["marks"]}
    answerable = [r for r in rows if r["answerable"]]
    kept = sum(len(m["citations"]) for m in marks["marks"])
    supported = sum(s == "yes" for m in marks["marks"] for s in m["citations"].values())
    dropped = sum(len(r.get("dropped_citations", [])) for r in rows)
    return {
        "answerable": count_verdicts(answerable, verdict_of),
        "answerable_search_found_all_needed": count_verdicts(
            [r for r in answerable if r["all_needed_retrieved"]], verdict_of
        ),
        "answerable_search_missed_some": count_verdicts(
            [r for r in answerable if not r["all_needed_retrieved"]], verdict_of
        ),
        "unanswerable": count_verdicts([r for r in rows if not r["answerable"]], verdict_of),
        "citations": {
            "total": kept + dropped,
            "dropped_by_code_check": dropped,
            "kept": kept,
            "marked_supported": supported,
            "marked_unsupported": kept - supported,
        },
    }


def run(questions_path: Path, model: str, command: str) -> None:
    testset = json.loads(questions_path.read_text(encoding="utf-8"))
    target = TARGETS[testset["target"]]
    _commit, functions, search = open_commit(target.clone, target.commit)
    problems = check_questions(testset["questions"], {f.id for f in functions})
    if problems:
        sys.exit("The question file has problems:\n" + "\n".join(problems))
    digest = model_digest(model)

    # Load the model before timing any question. Same settings as every question:
    # a different context size would load it again.
    start = time.perf_counter()
    ollama_chat(model, "Reply in JSON.", "Say hi.")
    load_seconds = time.perf_counter() - start

    rows, full, sheet = [], [], []
    for q in testset["questions"]:
        start = time.perf_counter()
        retrieved = retrieve(q["question"], functions, search)
        needed = needed_ranks(q["functions"], retrieved)
        row = {
            "id": q["id"],
            "answerable": q["answerable"],
            "retrieved": [f.id for f in retrieved],
            "needed": needed,
            "all_needed_retrieved": all(rank is not None for rank in needed.values()),
            "search_seconds": round(time.perf_counter() - start, 3),
        }
        start = time.perf_counter()
        try:
            answer = ask(q["question"], retrieved, model)
        except (RuntimeError, ValueError, KeyError) as e:
            row.update(error=str(e), seconds=round(time.perf_counter() - start, 1))
            print(f"#{q['id']} error: {e}")
            rows.append(row)
            full.append({**q, **row})
            sheet.append(sheet_section(q, row, retrieved, None))
            continue
        response = answer.ollama
        prompt_chars = len(SYSTEM) + len(build_prompt(q["question"], retrieved))
        prompt_tokens = response.get("prompt_eval_count")
        row.update(
            model_answered=answer.answerable,
            citations=[str(c) for c in answer.citations],
            dropped_citations=[str(c) for c in answer.dropped],
            prompt_chars=prompt_chars,
            prompt_tokens=prompt_tokens,
            chars_per_token=round(prompt_chars / prompt_tokens, 2) if prompt_tokens else None,
            answer_tokens=response.get("eval_count"),
            prompt_seconds=round(response.get("prompt_eval_duration", 0) / NANOSECONDS, 1),
            answer_seconds=round(response.get("eval_duration", 0) / NANOSECONDS, 1),
            seconds=round(time.perf_counter() - start, 1),
        )
        rows.append(row)
        full.append({**q, **row, "answer": answer.text})
        sheet.append(sheet_section(q, row, retrieved, answer))
        print(
            f"#{q['id']} {'answered' if answer.answerable else 'refused '}"
            f"  needed retrieved {sum(r is not None for r in needed.values())}/{len(needed)}"
            f"  citations {len(answer.citations)} kept, {len(answer.dropped)} dropped"
            f"  prompt {prompt_tokens} tokens, {prompt_chars} chars  {row['seconds']} s"
        )

    meta = provenance(command, target, embed.REVISION) | {
        "answer_model": model,
        "answer_model_digest": digest,
        "ollama_version": ollama_get("/api/version")["version"],
        "top_k": TOP_K,
        "context_tokens": CONTEXT_TOKENS,
        "max_answer_tokens": MAX_ANSWER_TOKENS,
        "temperature": 0,
        "seed": 0,
        "model_load_seconds": round(load_seconds, 1),
        "questions_file": questions_path.as_posix(),
    }
    summary = summarize(rows)
    name = run_name(questions_path, model)
    results_path = RESULTS / f"{name}.json"
    write_json(results_path, {**meta, "summary": summary, "per_question": rows})
    write_json(DATA / "ask" / f"{name}.json", {**meta, "summary": summary, "per_question": full})
    sheet_path = DATA / "ask" / f"{name}-sheet.md"
    sheet_path.write_text(
        f"# Marking sheet: {name}\n\n{HOW_TO_MARK}\n\n" + "\n\n".join(sheet) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    marks_path = RESULTS / f"{name}-marks.json"
    if marks_path.exists():
        print(f"kept the existing {marks_path.name}; delete it to mark this run from scratch")
    else:
        write_json(marks_path, blank_marks(rows, results_path.relative_to(ROOT).as_posix()))
    print(json.dumps(summary, indent=2))
    print(f"read {sheet_path.as_posix()}, then fill in {marks_path.as_posix()}")


def score_marks(questions_path: Path, model: str, command: str) -> None:
    name = run_name(questions_path, model)
    results_path = RESULTS / f"{name}.json"
    results = json.loads(results_path.read_text(encoding="utf-8"))
    marks_path = RESULTS / f"{name}-marks.json"
    marks = json.loads(marks_path.read_text(encoding="utf-8"))
    problems = check_marks(results["per_question"], marks)
    if problems:
        sys.exit(f"{marks_path.name} isn't ready:\n" + "\n".join(problems))
    results["marks"] = {
        "command": command,
        "date": datetime.now(UTC).isoformat(timespec="seconds"),
        "marks_file": marks_path.name,
        "marked_by": marks["marked_by"],
        "summary": score(results["per_question"], marks),
    }
    write_json(results_path, results)
    print(json.dumps(results["marks"]["summary"], indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description="Run `ask` over a file of questions.")
    parser.add_argument("questions", type=Path, help="a question file in evals/testsets/")
    parser.add_argument("--model", required=True, help="Ollama model, such as llama3.1:8b")
    parser.add_argument("--score", action="store_true", help="count the filled-in marks")
    args = parser.parse_args()
    command = "uv run python -m evals.ask " + shlex.join(sys.argv[1:])
    if args.score:
        score_marks(args.questions, args.model, command)
    else:
        run(args.questions, args.model, command)


if __name__ == "__main__":
    main()

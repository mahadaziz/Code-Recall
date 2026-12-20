"""Did the embedding model learn Scrapy's history? (stage 8)

    uv run python -m evals.leak

Splits Scrapy's questions at CUTOFF, when CodeRankEmbed's weights were first
uploaded to Hugging Face. Reads each commit from data/scrapy.git with git
cat-file. If at least MIN_AFTER questions are after the cutoff, compares vector
and combined search against BM25 on each part, using the scores already in
evals/results/scrapy-search.json. Runs no search and changes no settings. Saves
to evals/results/scrapy-date-split.json.

Two splits are reported:
- fixed: "after" means committed after the cutoff. The cutoff, this rule and
  MIN_AFTER were committed before the questions were counted.
- corrected: "after" also leaves out work that may have been public by the
  cutoff: commits authored by then, and GitHub squash merges of pull requests
  opened by then. This rule was chosen after the fixed split's scores were seen,
  because squashing gives a commit new dates. See docs/decisions.md, stage 8.
"""

import json
import re
import statistics
import sys
from datetime import UTC, datetime

from code_recall.gitsource import GitRepo
from evals.build import RESULTS, ROOT, TARGETS, ensure_clone, provenance, write_json
from evals.metrics import paired_bootstrap

# Hugging Face commit 236e7f021aa50ab68f37233f9dcfd54456056b79 of nomic-ai/CodeRankEmbed.
CUTOFF = datetime(2024, 11, 3, 19, 47, 27, tzinfo=UTC)
# The last issue or pull request opened on Scrapy's GitHub by the cutoff. Issues
# and pull requests share one numbering, handed out in order. From GitHub's search
# API on 2026-12-20: "repo:scrapy/scrapy is:pull-request created:<2024-11-03T19:47:27Z",
# newest first, gives #6524, opened 2024-11-02T20:02:34Z; with is:issue, #6523.
# The first opened after the cutoff are #6525 (issue, 2024-11-04T16:45:45Z) and #6526.
LAST_NUMBER_BEFORE_CUTOFF = 6524
# GitHub commits a squash merge itself and ends its subject with "(#<number>)".
GITHUB_COMMITTER = "<noreply@github.com>"
SQUASH_SUBJECT = re.compile(r"\(#(\d+)\)\s*$")
MIN_AFTER = 100
BOOTSTRAP_SEED = 0
BOOTSTRAP_RESAMPLES = 10_000
METHODS = ["bm25", "vector", "combined"]
# Each pair (a, b) reports how much higher a's recall@5 is than b's.
COMPARISONS = [("vector", "bm25"), ("combined", "bm25")]
SOURCE = RESULTS / "scrapy-search.json"
OUTPUT = RESULTS / "scrapy-date-split.json"


def commit_time(repo: GitRepo, commit: str, field: str = "committer") -> datetime:
    """When a commit was committed, or with field="author" authored, in UTC.

    Read from the commit object itself.
    """
    raw = repo.read(commit).decode("utf-8", errors="replace")
    for line in raw.splitlines():
        if line == "":
            break  # the headers end here and the message begins
        if line.startswith(field + " "):
            # "committer Name <email> 1730662047 +0100": seconds since 1970 in UTC,
            # then the person's time zone, which the seconds don't depend on.
            return datetime.fromtimestamp(int(line.split()[-2]), UTC)
    raise ValueError(f"commit {commit} has no {field} line")


def squashed_pull_request(repo: GitRepo, commit: str) -> int | None:
    """The pull request's number if GitHub squash-merged this commit, else None.

    Squashing gives the commit a new author date as well as a new committer date,
    so neither date shows when the work was first public. The number does.
    """
    raw = repo.read(commit).decode("utf-8", errors="replace")
    headers, _, message = raw.partition("\n\n")
    committer = next(line for line in headers.splitlines() if line.startswith("committer "))
    match = SQUASH_SUBJECT.search(message.split("\n", 1)[0])
    if GITHUB_COMMITTER in committer and match:
        return int(match.group(1))
    return None


def is_after(time: datetime) -> bool:
    """True if a time is strictly later than the cutoff."""
    return time > CUTOFF


def may_have_been_public(committed: datetime, authored: datetime, pull_request: int | None) -> bool:
    """True if the work behind a commit may have been public by the cutoff.

    That is, it was committed or authored by then, or GitHub squash-merged it
    from a pull request opened by then.
    """
    opened_early = pull_request is not None and pull_request <= LAST_NUMBER_BEFORE_CUTOFF
    return not is_after(committed) or not is_after(authored) or opened_early


def summarize(rows: list[dict], method: str) -> dict:
    return {
        "questions": len(rows),
        "recall@5": statistics.mean(row[method]["recall@5"] for row in rows),
        "mrr": statistics.mean(row[method]["rr"] for row in rows),
    }


def compare(rows: list[dict], a: str, b: str) -> dict:
    difference, low, high = paired_bootstrap(
        [row[a]["recall@5"] for row in rows],
        [row[b]["recall@5"] for row in rows],
        BOOTSTRAP_RESAMPLES,
        BOOTSTRAP_SEED,
    )
    return {"recall@5_difference": difference, "interval_low": low, "interval_high": high}


def groups(rows: list[dict]) -> dict[str, list[dict]]:
    """The three rows the test rules ask for."""
    return {
        "all": rows,
        "names a function": [r for r in rows if r["names_a_function"]],
        "doesn't": [r for r in rows if not r["names_a_function"]],
    }


def score_parts(parts: dict[str, list[dict]]) -> tuple[dict, dict]:
    """Recall@5 and MRR for each part, and each comparison with its interval."""
    summary = {
        part: {m: {g: summarize(rs, m) for g, rs in groups(part_rows).items()} for m in METHODS}
        for part, part_rows in parts.items()
    }
    comparisons = {
        part: {
            f"{a} - {b}": {g: compare(rs, a, b) for g, rs in groups(part_rows).items()}
            for a, b in COMPARISONS
        }
        for part, part_rows in parts.items()
    }
    return summary, comparisons


def print_scores(summary: dict, comparisons: dict) -> None:
    print(f"{'part':7} {'method':9} {'questions':18} {'n':>5} {'recall@5':>9} {'MRR':>6}")
    for part, by_method in summary.items():
        for method, by_group in by_method.items():
            for group, s in by_group.items():
                print(
                    f"{part:7} {method:9} {group:18} {s['questions']:5}"
                    f" {s['recall@5']:9.1%} {s['mrr']:6.3f}"
                )
    print(f"\nrecall@5 difference, 95% interval ({BOOTSTRAP_RESAMPLES:,} paired resamples)")
    for part, by_pair in comparisons.items():
        for pair, by_group in by_pair.items():
            for group, c in by_group.items():
                print(
                    f"{part:7} {pair:16} {group:18} {c['recall@5_difference'] * 100:+6.1f}"
                    f" points  [{c['interval_low'] * 100:+.1f}, {c['interval_high'] * 100:+.1f}]"
                )


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    target = TARGETS["scrapy"]
    repo = ensure_clone(target)
    source = json.loads(SOURCE.read_text(encoding="utf-8"))
    rows = source["per_question"]

    committed = {row["commit"]: commit_time(repo, row["commit"]) for row in rows}
    authored = {row["commit"]: commit_time(repo, row["commit"], "author") for row in rows}
    pull_request = {row["commit"]: squashed_pull_request(repo, row["commit"]) for row in rows}
    hidden = {
        c: not may_have_been_public(committed[c], authored[c], pull_request[c]) for c in committed
    }

    # The fixed split: committed after the cutoff.
    parts = {
        "before": [r for r in rows if not is_after(committed[r["commit"]])],
        "after": [r for r in rows if is_after(committed[r["commit"]])],
    }
    # The corrected split: also not written or opened as a pull request by then.
    corrected_parts = {
        "before": [r for r in rows if not hidden[r["commit"]]],
        "after": [r for r in rows if hidden[r["commit"]]],
    }
    after = [r["commit"] for r in parts["after"]]
    after_times = sorted(committed[c] for c in after)
    authored_early = [c for c in after if not is_after(authored[c])]
    squashed = [c for c in after if pull_request[c] is not None]
    opened_early = sorted(
        pull_request[c] for c in squashed if pull_request[c] <= LAST_NUMBER_BEFORE_CUTOFF
    )

    print(f"cutoff: {CUTOFF.isoformat()}")
    print(f"questions: {len(rows)}, before: {len(parts['before'])}, after: {len(after)}")
    if after_times:
        print(
            f"after questions run from {after_times[0].isoformat()} to {after_times[-1].isoformat()}"
        )
    print(f"after questions authored on or before the cutoff: {len(authored_early)}")
    print(f"after questions squash-merged by GitHub: {len(squashed)}")
    print(f"  from pull requests opened by the cutoff: {len(opened_early)} {opened_early}")
    print(
        f"corrected split: before {len(corrected_parts['before'])},"
        f" after {len(corrected_parts['after'])}"
    )

    here = GitRepo(ROOT)
    result = {
        **provenance("uv run python -m evals.leak", target, source["model_revision"]),
        "source_file": "evals/results/scrapy-search.json",
        "source_file_last_commit": here.git(
            "log", "-1", "--format=%H", "--", "evals/results/scrapy-search.json"
        ).strip(),
        "source_code_recall_commit": source["code_recall_commit"],
        "source_date": source["date"],
        "cutoff": CUTOFF.isoformat(),
        "cutoff_source": (
            "first upload of the weights, Hugging Face commit "
            "236e7f021aa50ab68f37233f9dcfd54456056b79 of nomic-ai/CodeRankEmbed; "
            "see docs/decisions.md, stage 8"
        ),
        "split_by": "committer date, strictly after the cutoff",
        "min_after": MIN_AFTER,
        "questions": {name: len(part) for name, part in parts.items()},
        "first_after": after_times[0].isoformat() if after_times else None,
        "last_after": after_times[-1].isoformat() if after_times else None,
        "after_authored_on_or_before_cutoff": len(authored_early),
        "after_squash_merged_by_github": len(squashed),
        "after_from_pull_requests_opened_by_cutoff": opened_early,
        "split_done": len(parts["after"]) >= MIN_AFTER,
    }
    corrected = {
        "split_by": (
            "committed and authored strictly after the cutoff, and not squash-merged "
            "from a pull request opened by the cutoff"
        ),
        "chosen": "after the fixed split's scores were seen; see docs/decisions.md, stage 8",
        "last_number_before_cutoff": LAST_NUMBER_BEFORE_CUTOFF,
        "last_number_source": (
            "GitHub search API, 2026-12-20: repo:scrapy/scrapy is:pull-request "
            "created:<2024-11-03T19:47:27Z, newest first: #6524; is:issue: #6523; "
            "first opened after: #6525 and #6526"
        ),
        "questions": {name: len(part) for name, part in corrected_parts.items()},
        "split_done": len(corrected_parts["after"]) >= MIN_AFTER,
    }

    if result["split_done"]:
        print("\n== fixed split: committed after the cutoff, fixed before counting ==")
        summary, comparisons = score_parts(parts)
        print_scores(summary, comparisons)
        result.update(
            {
                "bootstrap_seed": BOOTSTRAP_SEED,
                "bootstrap_resamples": BOOTSTRAP_RESAMPLES,
                "summary": summary,
                "comparisons": comparisons,
            }
        )
    else:
        print(f"fewer than {MIN_AFTER} after questions: no split scores computed")

    if corrected["split_done"]:
        print("\n== corrected split: chosen after seeing the fixed split's scores ==")
        summary, comparisons = score_parts(corrected_parts)
        print_scores(summary, comparisons)
        corrected.update({"summary": summary, "comparisons": comparisons})
    result["corrected"] = corrected

    result["per_question"] = [
        {
            "commit": row["commit"],
            "committed": committed[row["commit"]].isoformat(),
            "authored": authored[row["commit"]].isoformat(),
            "squashed_pull_request": pull_request[row["commit"]],
            "after": is_after(committed[row["commit"]]),
            "after_corrected": hidden[row["commit"]],
        }
        for row in rows
    ]
    write_json(OUTPUT, result)


if __name__ == "__main__":
    main()

"""Did the embedding model learn Scrapy's history? (stage 8)

    uv run python -m evals.leak

Splits Scrapy's questions at CUTOFF, when CodeRankEmbed's weights were first
uploaded to Hugging Face, so no question after it can be in the model's training
data. Reads each commit's committer time from data/scrapy.git with git cat-file.
If at least MIN_AFTER questions are after the cutoff, compares vector and combined
search against BM25 on each part, using the scores already in
evals/results/scrapy-search.json. Runs no search and changes no settings. Saves
to evals/results/scrapy-date-split.json.

docs/decisions.md, stage 8, says where the cutoff comes from. It and MIN_AFTER
were fixed and committed before the questions were counted.
"""

import json
import statistics
import sys
from datetime import UTC, datetime

from code_recall.gitsource import GitRepo
from evals.build import RESULTS, ROOT, TARGETS, ensure_clone, provenance, write_json
from evals.metrics import paired_bootstrap

# Hugging Face commit 236e7f021aa50ab68f37233f9dcfd54456056b79 of nomic-ai/CodeRankEmbed.
CUTOFF = datetime(2024, 11, 3, 19, 47, 27, tzinfo=UTC)
MIN_AFTER = 100
BOOTSTRAP_SEED = 0
BOOTSTRAP_RESAMPLES = 10_000
METHODS = ["bm25", "vector", "combined"]
# Each pair (a, b) reports how much higher a's recall@5 is than b's.
COMPARISONS = [("vector", "bm25"), ("combined", "bm25")]
SOURCE = RESULTS / "scrapy-search.json"
OUTPUT = RESULTS / "scrapy-date-split.json"


def committer_time(repo: GitRepo, commit: str) -> datetime:
    """When a commit was committed, in UTC, read from the commit object itself."""
    raw = repo.read(commit).decode("utf-8", errors="replace")
    for line in raw.splitlines():
        if line == "":
            break  # the headers end here and the message begins
        if line.startswith("committer "):
            # "committer Name <email> 1730662047 +0100": seconds since 1970 in UTC,
            # then the committer's time zone, which the seconds don't depend on.
            return datetime.fromtimestamp(int(line.split()[-2]), UTC)
    raise ValueError(f"commit {commit} has no committer line")


def is_after(time: datetime) -> bool:
    """True if a commit is strictly later than the cutoff."""
    return time > CUTOFF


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


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    target = TARGETS["scrapy"]
    repo = ensure_clone(target)
    source = json.loads(SOURCE.read_text(encoding="utf-8"))
    rows = source["per_question"]

    times = {row["commit"]: committer_time(repo, row["commit"]) for row in rows}
    parts = {
        "before": [r for r in rows if not is_after(times[r["commit"]])],
        "after": [r for r in rows if is_after(times[r["commit"]])],
    }
    after_times = sorted(times[r["commit"]] for r in parts["after"])
    print(f"cutoff: {CUTOFF.isoformat()}")
    print(f"questions: {len(rows)}, before: {len(parts['before'])}, after: {len(parts['after'])}")
    if after_times:
        print(
            f"after questions run from {after_times[0].isoformat()} to {after_times[-1].isoformat()}"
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
        "split_done": len(parts["after"]) >= MIN_AFTER,
    }

    if result["split_done"]:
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
        print(f"\n{'part':7} {'method':9} {'questions':18} {'n':>5} {'recall@5':>9} {'MRR':>6}")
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

    result["per_question"] = [
        {
            "commit": row["commit"],
            "committed": times[row["commit"]].isoformat(),
            "after": is_after(times[row["commit"]]),
        }
        for row in rows
    ]
    write_json(OUTPUT, result)


if __name__ == "__main__":
    main()

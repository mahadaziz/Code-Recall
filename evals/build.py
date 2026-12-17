"""Build a test set: real commit subjects are the questions, the functions they changed are the answers.

    uv run python -m evals.build flask              build evals/testsets/flask.jsonl
    uv run python -m evals.build flask --sample 50  print 50 questions to mark fair or unfair

The test set holds only commit hashes, file paths and function names. Subjects and
code are read from the local clone in data/ whenever they're needed.
"""

import argparse
import json
import random
import re
import subprocess
import sys
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from code_recall.gitsource import Commit, GitRepo
from code_recall.parse import Function, parse_functions

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
TESTSETS = ROOT / "evals" / "testsets"
RESULTS = ROOT / "evals" / "results"


@dataclass(frozen=True)
class Target:
    """A repo we test on, pinned to one commit."""

    name: str
    url: str
    commit: str
    include: tuple[str, ...]  # source folders
    exclude: tuple[str, ...] = ()  # folders inside them that don't count

    @property
    def clone(self) -> Path:
        return DATA / f"{self.name}.git"

    def is_source(self, path: str) -> bool:
        return (
            path.endswith(".py")
            and path.startswith(self.include)
            and not path.startswith(self.exclude)
        )


TARGETS = {
    "flask": Target(
        name="flask",
        url="https://github.com/pallets/flask",
        commit="49943b5a94413a530761350f04e896f76e8d620e",
        include=("src/flask/", "flask/"),
        exclude=("flask/testsuite/",),
    ),
    "scrapy": Target(
        name="scrapy",
        url="https://github.com/scrapy/scrapy",
        commit="585bfeca02fe6a089d431439958ff8b7c7ac610c",
        include=("scrapy/",),
    ),
}

FIRST_DATE = "2015-01-01"
MIN_WORDS = 4
MAX_FILES = 3
MAX_FUNCTIONS = 5
SKIP_WORDS = re.compile(
    r"\b(typos?|format|formatting|black|flake8|lint|style|bump|release|version|changelog"
    r"|docs?|docstrings?|documentation|whitespace|pre-commit|pyupgrade|imports?|typing"
    r"|annotations?|mypy|type hints?|spelling|grammar|wording|revert|cleanup|clean up)\b"
)
# Bots on GitHub end their name in "[bot]", except ImgBot, which compresses images.
BOT_NAMES = {"ImgBotApp"}
SAMPLE_SEED = 1


def is_bot(author_name: str) -> bool:
    return author_name.endswith("[bot]") or author_name in BOT_NAMES


def source_files(commit: Commit, target: Target) -> list[str]:
    return sorted(path for path in commit.files if target.is_source(path))


def changed_functions(before: list[Function], after: list[Function]) -> list[str]:
    """IDs of the functions in `before` that `after` changed or removed, in file order.

    Definitions that share an ID are compared as a group: the ID counts as changed
    if any of them changed, or one was added or removed.
    """
    old: dict[str, list[str]] = {}
    for f in before:
        old.setdefault(f.id, []).append(f.source)
    new: dict[str, list[str]] = {}
    for f in after:
        new.setdefault(f.id, []).append(f.source)
    return [fid for fid in old if old[fid] != new.get(fid)]


def changed_in_commit(repo: GitRepo, commit: Commit, target: Target) -> list[str]:
    """IDs of functions that existed in the parent and that the commit changed or removed.

    Raises SyntaxError or ValueError if a touched file doesn't parse before or after.
    """
    answers = []
    for path in source_files(commit, target):
        before = repo.read(f"{commit.parents[0]}:{path}")  # None if the commit added the file
        after = repo.read(f"{commit.hash}:{path}")  # None if the commit deleted it
        answers += changed_functions(
            parse_functions(path, before) if before is not None else [],
            parse_functions(path, after) if after is not None else [],
        )
    return answers


def build(repo: GitRepo, target: Target) -> tuple[list[dict], dict[str, int]]:
    """Apply the test rules to the history behind the pinned commit.

    Returns the questions, oldest first, and how many commits are left after each rule.
    """
    commits = [c for c in repo.log(target.commit) if len(c.parents) == 1]
    counts = {"non-merge commits with a parent": len(commits)}

    commits = [c for c in commits if c.date[:10] >= FIRST_DATE]
    counts[f"dated {FIRST_DATE} or later"] = len(commits)

    commits = [c for c in commits if not is_bot(c.author_name)]
    counts["author isn't a bot"] = len(commits)

    commits = [c for c in commits if 1 <= len(source_files(c, target)) <= MAX_FILES]
    counts[f"touches 1 to {MAX_FILES} source files"] = len(commits)

    commits = [c for c in commits if len(c.subject.split()) >= MIN_WORDS]
    counts[f"subject has at least {MIN_WORDS} words"] = len(commits)

    commits = [c for c in commits if not SKIP_WORDS.search(c.subject.lower())]
    counts["subject has no skipped words"] = len(commits)

    parsed = []
    questions = []
    for commit in reversed(commits):
        try:
            answers = changed_in_commit(repo, commit, target)
        except (SyntaxError, ValueError):
            continue
        parsed.append(commit)
        if 1 <= len(answers) <= MAX_FUNCTIONS:
            questions.append(
                {"commit": commit.hash, "parent": commit.parents[0], "answers": answers}
            )
    counts["touched files parse as Python 3, before and after"] = len(parsed)
    counts[f"changed or removed 1 to {MAX_FUNCTIONS} existing functions"] = len(questions)
    return questions, counts


def testset_path(target: Target) -> Path:
    return TESTSETS / f"{target.name}.jsonl"


def load_questions(target: Target) -> list[dict]:
    with open(testset_path(target), encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def subjects(repo: GitRepo, target: Target) -> dict[str, str]:
    """Commit hash to subject line, read from the local clone."""
    return {c.hash: c.subject for c in repo.log(target.commit)}


def ensure_clone(target: Target) -> GitRepo:
    """Clone the full history (no working files) into data/ the first time."""
    if not target.clone.exists():
        subprocess.run(
            ["git", "clone", "--bare", target.url, str(target.clone)],
            check=True,
            encoding="utf-8",
        )
    return GitRepo(target.clone)


def provenance(command: str, target: Target, model_revision: str | None = None) -> dict:
    """What every results file records, so each number can be traced and reproduced."""
    here = GitRepo(ROOT)
    try:
        commit = here.git("rev-parse", "HEAD").strip()
    except subprocess.CalledProcessError:
        commit = None  # no commits yet
    return {
        "command": command,
        "date": datetime.now(UTC).isoformat(timespec="seconds"),
        "code_recall_commit": commit,
        "code_recall_uncommitted_changes": here.git("status", "--porcelain") != "",
        "target_repo": target.url,
        "target_commit": target.commit,
        "model_revision": model_revision,
    }


def write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8", newline="\n")


def print_sample(repo: GitRepo, target: Target, n: int) -> None:
    """Print n questions, picked with a fixed seed, with the functions they changed."""
    subject_of = subjects(repo, target)
    sample = random.Random(SAMPLE_SEED).sample(load_questions(target), n)
    for i, q in enumerate(sample, 1):
        print(f"{i:2}. [{q['commit'][:10]}] {subject_of[q['commit']]}")
        for answer in q["answers"]:
            print(f"      {answer}")


def count_marks(marks: list[dict]) -> dict:
    """How many of the marked sample questions are unfair."""
    unmarked = [m["number"] for m in marks if m["mark"] is None]
    if unmarked:
        raise ValueError(f"questions not marked yet: {unmarked}")
    unfair = [m["number"] for m in marks if m["mark"] == "unfair"]
    return {
        "marked": len(marks),
        "unfair": len(unfair),
        "unfair_share": len(unfair) / len(marks),
        "unfair_numbers": unfair,
        "marked_by": sorted({m["marked_by"] for m in marks}),
    }


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")  # subjects can contain any character
    parser = argparse.ArgumentParser(description="Build a test set from a repo's history.")
    parser.add_argument("repo", choices=TARGETS)
    parser.add_argument("--sample", type=int, metavar="N", help="print N questions to mark")
    parser.add_argument("--marks", action="store_true", help="record the share marked unfair")
    args = parser.parse_args()
    target = TARGETS[args.repo]
    command = "uv run python -m evals.build " + " ".join(sys.argv[1:])

    if args.marks:
        marks_file = TESTSETS / f"{target.name}-marks.json"
        counts = count_marks(json.loads(marks_file.read_text(encoding="utf-8"))["marks"])
        write_json(
            RESULTS / f"{target.name}-fairness.json", {**provenance(command, target), **counts}
        )
        print(
            f"{counts['unfair']} of {counts['marked']} marked unfair ({counts['unfair_share']:.0%})"
        )
        return

    repo = ensure_clone(target)
    if args.sample:
        print_sample(repo, target, args.sample)
        return

    questions, counts = build(repo, target)
    TESTSETS.mkdir(parents=True, exist_ok=True)
    with open(testset_path(target), "w", encoding="utf-8", newline="\n") as f:
        f.writelines(json.dumps(q) + "\n" for q in questions)
    write_json(
        RESULTS / f"{target.name}-testset.json",
        {**provenance(command, target), "commits_left_after_each_rule": counts},
    )
    for label, count in counts.items():
        print(f"{count:6}  {label}")


if __name__ == "__main__":
    main()

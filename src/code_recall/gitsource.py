"""Read a repo's history and old file contents straight from git.

Nothing is ever checked out. Old files come from one long-running
`git cat-file --batch` process, which is fast and never changes line endings.
"""

import subprocess
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from code_recall.parse import Function, parse_functions


@dataclass(frozen=True)
class Commit:
    hash: str
    parents: tuple[str, ...]
    author_name: str
    # When the commit landed (the committer date, which `git log --since` also uses),
    # ISO 8601 in the committer's time zone, e.g. "2015-03-01T12:00:00+01:00".
    date: str
    subject: str
    files: tuple[str, ...]  # files changed against the parent, with renames shown as delete + add


class GitRepo:
    def __init__(self, path: Path):
        self.path = path
        self._cat_file: subprocess.Popen | None = None
        self._parsed: dict[tuple[str, str], list[Function] | None] = {}

    def git(self, *args: str) -> str:
        """Run a git command in this repo and return what it prints."""
        result = subprocess.run(
            ["git", "-C", str(self.path), *args],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",  # a few old commit messages aren't valid UTF-8
            check=True,
        )
        return result.stdout

    def resolve(self, rev: str) -> str:
        """The full hash of the commit rev names: a hash, short hash, branch or tag."""
        return self.git("rev-parse", "--verify", f"{rev}^{{commit}}").strip()

    def log(self, rev: str) -> list[Commit]:
        """Every non-merge commit reachable from rev, newest first."""
        # \x01 starts each commit and \x00 separates its fields, because
        # neither can appear in a subject line or a file name.
        out = self.git(
            "-c", "core.quotePath=false",
            "log", "--no-merges", "--no-renames", "--name-only",
            "--format=%x01%H%x00%P%x00%an%x00%cI%x00%s",
            rev,
        )  # fmt: skip
        commits = []
        for chunk in out.split("\x01")[1:]:
            header, _, file_lines = chunk.partition("\n")
            hash_, parents, author_name, date, subject = header.split("\x00")
            commits.append(
                Commit(
                    hash=hash_,
                    parents=tuple(parents.split()),
                    author_name=author_name,
                    date=date,
                    subject=subject,
                    files=tuple(line for line in file_lines.splitlines() if line),
                )
            )
        return commits

    def read(self, name: str) -> bytes | None:
        """Return the bytes of a blob, or None if it doesn't exist.

        name is a blob hash or "<commit>:<path>".
        """
        if self._cat_file is None:
            self._cat_file = subprocess.Popen(
                ["git", "-C", str(self.path), "cat-file", "--batch"],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
            )
        stdin, stdout = self._cat_file.stdin, self._cat_file.stdout
        stdin.write(name.encode("utf-8") + b"\n")
        stdin.flush()
        # The reply is "<hash> <type> <size>\n<content>\n", or "<name> missing\n".
        header = stdout.readline().decode("utf-8").split()
        if header[-1] == "missing":
            return None
        data = stdout.read(int(header[2]))
        stdout.read(1)  # the newline after the content
        return data

    def list_files(self, commit: str) -> dict[str, str]:
        """Map every file path at the commit to its blob hash."""
        out = self.git("-c", "core.quotePath=false", "ls-tree", "-r", commit)
        files = {}
        for line in out.splitlines():
            info, path = line.split("\t", 1)
            _mode, kind, blob = info.split()
            if kind == "blob":
                files[path] = blob
        return files

    def functions_at(self, commit: str, is_source: Callable[[str], bool]) -> list[Function]:
        """Every function in the commit's source files, ordered by path, then line.

        Files that don't parse as Python 3 are skipped; see unparseable().
        Each file version is parsed once, however many commits share it.
        """
        found = []
        for path, blob in sorted(self.list_files(commit).items()):
            if not is_source(path):
                continue
            key = (path, blob)
            if key not in self._parsed:
                try:
                    self._parsed[key] = parse_functions(path, self.read(blob))
                except (SyntaxError, ValueError):
                    self._parsed[key] = None
            found.extend(self._parsed[key] or [])
        return found

    def unparseable(self) -> list[tuple[str, str]]:
        """(path, blob) of every file functions_at() had to skip so far."""
        return [key for key, funcs in self._parsed.items() if funcs is None]

    def close(self) -> None:
        if self._cat_file is not None:
            self._cat_file.stdin.close()
            self._cat_file.wait()
            self._cat_file = None

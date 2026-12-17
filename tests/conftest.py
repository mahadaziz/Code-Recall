import os
import subprocess
from pathlib import Path

import pytest


class TinyRepo:
    """A throwaway git repo for tests. Each commit sets its own author and date."""

    def __init__(self, path: Path):
        self.path = path
        path.mkdir()
        self.git("init", "-q")
        self.git("config", "core.autocrlf", "false")
        self.git("config", "commit.gpgsign", "false")

    def git(self, *args: str, env: dict[str, str] | None = None) -> str:
        result = subprocess.run(
            ["git", "-C", str(self.path), *args],
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=True,
            env=env,
        )
        return result.stdout

    def commit(
        self,
        message: str,
        files: dict[str, str | None],
        author: str = "Dev",
        date: str = "2020-01-01T12:00:00+00:00",
    ) -> str:
        """Write files (None deletes one), commit them and return the new hash.

        `date` is the committer date. The author date is always 2001, so tests
        show that the test rules go by the committer date.
        """
        for name, text in files.items():
            file = self.path / name
            if text is None:
                file.unlink()
            else:
                file.parent.mkdir(parents=True, exist_ok=True)
                file.write_text(text, encoding="utf-8", newline="\n")
        self.git("add", "-A")
        env = {
            **os.environ,
            "GIT_AUTHOR_NAME": author,
            "GIT_AUTHOR_EMAIL": "dev@example.com",
            "GIT_AUTHOR_DATE": "2001-01-01T00:00:00+00:00",
            "GIT_COMMITTER_NAME": author,
            "GIT_COMMITTER_EMAIL": "dev@example.com",
            "GIT_COMMITTER_DATE": date,
        }
        self.git("commit", "-q", "--allow-empty", "-m", message, env=env)
        return self.git("rev-parse", "HEAD").strip()


@pytest.fixture
def tiny_repo(tmp_path: Path) -> TinyRepo:
    return TinyRepo(tmp_path / "repo")

"""The code-recall command.

    code-recall index data/flask.git --commit 49943b5 --include src/flask/
    code-recall serve data/flask.git --commit 49943b5

`index` stores a commit's functions in Postgres and embeds any that have no
vector yet. `serve` runs the MCP server over that commit; it only reads.
Start Postgres first with `docker compose up -d`.
"""

import argparse
import sys
from pathlib import Path

from code_recall import embed, store
from code_recall.gitsource import GitRepo
from code_recall.server import serve


def index(repo_path: Path, rev: str, folders: tuple[str, ...]) -> None:
    """Store the commit's functions from .py files under the folders, then embed them.

    folders are path prefixes such as "src/flask/"; ("",) means every .py file.
    """
    repo = GitRepo(repo_path)
    commit = repo.resolve(rev)
    conn = store.connect()
    if store.is_indexed(conn, commit):
        print(f"{commit} is already indexed")
    else:
        functions = repo.functions_at(
            commit, lambda path: path.endswith(".py") and path.startswith(folders)
        )
        new_bodies = store.index_commit(conn, commit, functions)
        print(f"indexed {len(functions)} functions at {commit}, {new_bodies} new bodies")
        for path, _blob in repo.unparseable():
            print(f"skipped {path}: it doesn't parse as Python 3")
    repo.close()
    embed.embed_missing(conn, embed.load_model())


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="code-recall", description="Find functions in a Python repo from a question."
    )
    commands = parser.add_subparsers(dest="command", required=True)

    index_parser = commands.add_parser("index", help="store a commit's functions and embed them")
    index_parser.add_argument("repo", type=Path, help="path to a git repo")
    index_parser.add_argument("--commit", default="HEAD", help="commit to index (default: HEAD)")
    index_parser.add_argument(
        "--include",
        action="append",
        metavar="FOLDER",
        help="only index .py files under this folder, such as src/flask/; repeat for"
        " more folders (default: every .py file)",
    )

    serve_parser = commands.add_parser("serve", help="run the MCP server over stdin and stdout")
    serve_parser.add_argument("repo", type=Path, help="path to a git repo")
    serve_parser.add_argument("--commit", default="HEAD", help="indexed commit to serve")

    args = parser.parse_args()
    if args.command == "index":
        index(args.repo, args.commit, tuple(args.include or [""]))
    elif args.command == "serve":
        serve(args.repo, args.commit)
    else:
        sys.exit(f"unknown command {args.command}")


if __name__ == "__main__":
    main()

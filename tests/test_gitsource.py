from code_recall.gitsource import GitRepo


def is_py(path: str) -> bool:
    return path.endswith(".py")


def test_log_lists_commits_newest_first_with_their_files(tiny_repo):
    first = tiny_repo.commit("Start", {"pkg/a.py": "def f():\n    pass\n"})
    second = tiny_repo.commit(
        "Rename a to b and touch the readme",
        {"pkg/a.py": None, "pkg/b.py": "def f():\n    pass\n", "README": "hi\n"},
        author="Ana",
        date="2016-05-04T10:00:00+02:00",
    )
    repo = GitRepo(tiny_repo.path)

    commits = repo.log("HEAD")

    assert [c.hash for c in commits] == [second, first]
    newest = commits[0]
    assert newest.parents == (first,)
    assert newest.author_name == "Ana"
    assert newest.date == "2016-05-04T10:00:00+02:00"
    assert newest.subject == "Rename a to b and touch the readme"
    # With renames off, a move shows up as a delete plus an add.
    assert sorted(newest.files) == ["README", "pkg/a.py", "pkg/b.py"]


def test_read_old_versions_without_checkout(tiny_repo):
    old = tiny_repo.commit("Start", {"a.py": "x = 1\n"})
    tiny_repo.commit("Change", {"a.py": "x = 2\n"})
    repo = GitRepo(tiny_repo.path)

    assert repo.read(f"{old}:a.py") == b"x = 1\n"
    assert repo.read("HEAD:a.py") == b"x = 2\n"
    assert repo.read("HEAD:missing.py") is None
    repo.close()


def test_functions_at_reads_every_source_file_in_path_order(tiny_repo):
    tiny_repo.commit(
        "Start",
        {
            "pkg/b.py": "def second():\n    pass\n",
            "pkg/a.py": "def first():\n    pass\n\ndef also_first():\n    pass\n",
            "notes.txt": "def not_code(): pass\n",
            "pkg/old.py": "def f():\n    print 'python 2'\n",
        },
    )
    repo = GitRepo(tiny_repo.path)

    funcs = repo.functions_at("HEAD", is_py)

    assert [f.id for f in funcs] == [
        "pkg/a.py::first",
        "pkg/a.py::also_first",
        "pkg/b.py::second",
    ]
    assert [path for path, _blob in repo.unparseable()] == ["pkg/old.py"]
    repo.close()

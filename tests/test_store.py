import psycopg
import pytest

from code_recall import store
from code_recall.gitsource import GitRepo
from code_recall.parse import Function

FIRST = """\
def open_session(app):
    return app.session


def save_session(app, session):
    app.store(session)


class Cookie:
    def read(self):
        return self.value
"""

# save_session gains a line; open_session moves down two lines without changing.
SECOND = """\
# Sessions.

def open_session(app):
    return app.session


def save_session(app, session):
    session.modified = False
    app.store(session)


class Cookie:
    def read(self):
        return self.value
"""


def is_py(path: str) -> bool:
    return path.endswith(".py")


def count(conn, table: str) -> int:
    return conn.execute(f"SELECT count(*) FROM {table}").fetchone()[0]


def test_split_identifier():
    assert store.split_identifier("open_session") == ["open", "session"]
    assert store.split_identifier("openSession") == ["open", "session"]
    assert store.split_identifier("HTTPServer") == ["http", "server"]
    assert store.split_identifier("getURL") == ["get", "url"]
    assert store.split_identifier("__init__") == ["init"]
    assert store.split_identifier("utf8") == ["utf", "8"]


def test_code_tokens_keep_the_whole_identifier_and_its_parts():
    assert store.code_tokens("self.openSession(open_session)") == [
        "self",
        "opensession", "open", "session",
        "open_session", "open", "session",
    ]  # fmt: skip
    # A word that is its own only part isn't repeated.
    assert store.code_tokens("Session session") == ["session", "session"]


def test_indexing_a_second_commit_stores_only_the_bodies_that_changed(db, tiny_repo):
    first = tiny_repo.commit("Start", {"app/sessions.py": FIRST})
    second = tiny_repo.commit("Reset modified after saving", {"app/sessions.py": SECOND})
    repo = GitRepo(tiny_repo.path)

    assert store.index_commit(db, first, repo.functions_at(first, is_py)) == 3
    assert store.index_commit(db, second, repo.functions_at(second, is_py)) == 1
    repo.close()

    assert count(db, "bodies") == 4  # 3 from the first commit, plus the new save_session
    assert count(db, "functions") == 6  # 3 functions in each commit
    stored = store.load_functions(db, second)
    assert [(f.id, f.start, f.end) for f in stored] == [
        ("app/sessions.py::open_session", 3, 4),  # moved, so its lines are new
        ("app/sessions.py::save_session", 7, 9),
        ("app/sessions.py::Cookie.read", 13, 14),
    ]
    assert stored[1].source == (
        "def save_session(app, session):\n    session.modified = False\n    app.store(session)"
    )
    assert stored[1].tokens[:4] == ["def", "save_session", "save", "session"]


def test_identical_functions_share_one_body(db):
    source = "def close(self):\n    pass"
    functions = [
        Function("a.py", "A.close", 1, 2, source),
        Function("b.py", "B.close", 1, 2, source),
    ]

    assert store.index_commit(db, "c1", functions) == 1
    assert [f.id for f in store.load_functions(db, "c1")] == ["a.py::A.close", "b.py::B.close"]


def test_definitions_sharing_an_id_are_stored_separately(db):
    functions = [
        Function("a.py", "A.name", 1, 3, "@property\ndef name(self):\n    return self._name"),
        Function("a.py", "A.name", 5, 7, "@name.setter\ndef name(self, value):\n    self._name = value"),
    ]  # fmt: skip

    store.index_commit(db, "c1", functions)

    assert [(f.id, f.start) for f in store.load_functions(db, "c1")] == [
        ("a.py::A.name", 1),
        ("a.py::A.name", 5),
    ]


def test_is_indexed_and_indexing_twice_is_an_error(db):
    functions = [Function("a.py", "f", 1, 2, "def f():\n    pass")]
    assert not store.is_indexed(db, "c1")

    store.index_commit(db, "c1", functions)

    assert store.is_indexed(db, "c1")
    with pytest.raises(psycopg.errors.UniqueViolation):
        store.index_commit(db, "c1", functions)
    # The failed attempt stored nothing.
    assert count(db, "functions") == 1


def key(f: Function) -> tuple[str, str, str]:
    """The key a function's vector is stored under: body hash, path, qualname."""
    return (store.body_hash(f.source), f.path, f.qualname)


def test_vectors_are_kept_per_function_text_and_model_revision(db):
    f = Function("a.py", "f", 1, 2, "def f():\n    pass")
    g = Function("a.py", "g", 4, 5, "def g():\n    return 1")
    store.index_commit(db, "c1", [f, g])
    # In c2, f's body moved to another file: same body, new path, so a new text.
    moved = Function("b.py", "f", 1, 2, "def f():\n    pass")
    store.index_commit(db, "c2", [moved, g])
    assert [row[:3] for row in store.functions_without_vector(db, "rev1")] == sorted(
        [key(f), key(g), key(moved)]
    )

    vector = [0.5, -1.25] + [0.0] * 766
    store.save_vectors(db, "rev1", [key(f), key(g)], [vector, vector])

    assert store.functions_without_vector(db, "rev1") == [(*key(moved), "def f():\n    pass")]
    # Another revision of the model needs its own vectors.
    assert len(store.functions_without_vector(db, "rev2")) == 3
    text = db.execute("SELECT vector::text FROM vectors WHERE path = 'a.py' AND qualname = 'f'")
    assert [float(x) for x in text.fetchone()[0].strip("[]").split(",")] == vector

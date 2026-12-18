"""The MCP server's two tools, called through an in-memory MCP client.

Search here is BM25 alone, so the tests need neither Postgres nor the model.
"""

import anyio
from mcp import Client

from code_recall import store
from code_recall.parse import parse_functions
from code_recall.search import Bm25
from code_recall.server import MAX_LIMIT, create_server

SESSIONS = """\
import functools


def open_session(app, request):
    \"\"\"Load the session from the request's cookie.\"\"\"
    cookie = request.cookies.get(app.session_cookie_name)
    if cookie is None:
        return app.new_session()
    return app.load_session(cookie)


@functools.cache
def save_session(app, session, response):
    response.set_cookie(app.session_cookie_name, session.dump())


class Request:
    @property
    def path(self):
        return self._path

    @path.setter
    def path(self, value):
        self._path = value
"""

ROUTING = """\
def match_route(rule, url):
    return rule.pattern.match(url)


def build_url(endpoint, values):
    return "/" + endpoint
"""


def stored(path: str, source: str) -> list[store.StoredFunction]:
    return [
        store.StoredFunction(
            f.path, f.qualname, f.start, f.end, f.source, store.code_tokens(f.source)
        )
        for f in parse_functions(path, source.encode("utf-8"))
    ]


FUNCTIONS = stored("app/sessions.py", SESSIONS) + stored("app/routing.py", ROUTING)
SERVER = create_server("app.git", "abc123", FUNCTIONS, Bm25(FUNCTIONS).search)


def call(tool: str, arguments: dict):
    async def go():
        async with Client(SERVER) as client:
            return await client.call_tool(tool, arguments)

    return anyio.run(go)


def error_text(result) -> str:
    assert result.is_error
    return result.content[0].text


def test_two_read_only_tools_that_describe_what_comes_back():
    async def go():
        async with Client(SERVER) as client:
            return (await client.list_tools()).tools

    tools = {tool.name: tool for tool in anyio.run(go)}

    assert sorted(tools) == ["get_function", "search_code"]
    for tool in tools.values():
        assert tool.annotations.read_only_hint
    assert set(tools["search_code"].input_schema["properties"]) == {"query", "limit"}
    assert tools["search_code"].input_schema["required"] == ["query"]
    assert set(tools["get_function"].input_schema["properties"]) == {"path", "name"}
    for word in ["start_line", "end_line", "score", "preview", "get_function"]:
        assert word in tools["search_code"].description
    assert "getter and setter" in tools["get_function"].description


def test_search_code_returns_the_best_matches_first():
    result = call("search_code", {"query": "save the session cookie", "limit": 2})

    assert not result.is_error
    hits = result.structured_content["result"]
    assert [(h["path"], h["name"]) for h in hits] == [
        ("app/sessions.py", "save_session"),
        ("app/sessions.py", "open_session"),
    ]
    assert hits[0]["start_line"] == 12  # the decorator's line
    assert hits[0]["end_line"] == 14
    assert hits[0]["score"] > hits[1]["score"] > 0


def test_search_code_returns_five_by_default():
    result = call("search_code", {"query": "session"})
    assert len(result.structured_content["result"]) == 5


def test_preview_is_the_first_lines_indented_as_in_the_file():
    result = call("search_code", {"query": "path setter", "limit": 1})

    hit = result.structured_content["result"][0]
    assert (hit["name"], hit["start_line"]) == ("Request.path", 22)
    assert hit["preview"] == (
        "    @path.setter\n    def path(self, value):\n        self._path = value"
    )

    result = call("search_code", {"query": "open session from the request cookie", "limit": 1})
    assert result.structured_content["result"][0]["preview"] == (
        "def open_session(app, request):\n"
        '    """Load the session from the request\'s cookie."""\n'
        "    cookie = request.cookies.get(app.session_cookie_name)\n"
        "    if cookie is None:\n"
        "        return app.new_session()"
    )


def test_search_code_rejects_a_bad_limit_or_an_empty_query():
    for limit in [0, MAX_LIMIT + 1]:
        assert "limit must be from 1 to 20" in error_text(
            call("search_code", {"query": "session", "limit": limit})
        )
    assert "query is empty" in error_text(call("search_code", {"query": "  "}))


def test_get_function_returns_the_full_source():
    result = call("get_function", {"path": "app/routing.py", "name": "build_url"})

    assert result.structured_content["result"] == [
        {
            "path": "app/routing.py",
            "name": "build_url",
            "start_line": 5,
            "end_line": 6,
            "source": 'def build_url(endpoint, values):\n    return "/" + endpoint',
        }
    ]


def test_get_function_returns_every_definition_that_shares_the_name():
    result = call("get_function", {"path": "app/sessions.py", "name": "Request.path"})

    definitions = result.structured_content["result"]
    assert [(d["start_line"], d["end_line"]) for d in definitions] == [(18, 20), (22, 24)]
    assert definitions[1]["source"].startswith("    @path.setter\n")


def test_get_function_explains_a_name_it_cant_find():
    # The method's own name alone isn't enough: it needs the class too.
    text = error_text(call("get_function", {"path": "app/sessions.py", "name": "path"}))
    assert "no function 'path' in 'app/sessions.py'" in text
    assert "Flask.run" in text


def test_get_function_never_opens_the_path(tmp_path):
    # A real file with a function in it: get_function must not read it.
    outside = tmp_path / "secret.py"
    outside.write_text("def build_url():\n    return 'secret'\n", encoding="utf-8")

    for path in [str(outside), "../" * 5 + "etc/passwd", "app/../app/routing.py"]:
        assert call("get_function", {"path": path, "name": "build_url"}).is_error

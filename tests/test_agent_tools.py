"""The agent's tools and model, around the loop: grep, the MCP tools behind each
setup, and the Ollama chat. The MCP server runs in memory with BM25 alone, and
Ollama is faked, so the tests need neither Postgres nor a model."""

import io
import json

import anyio
import pytest
from mcp import Client

from code_recall import ask as ask_module
from code_recall import store
from code_recall.agent import (
    CONTEXT_TOKENS,
    GREP,
    GREP_MAX_LINES,
    SETUPS,
    SUBMIT_ANSWER,
    AgentRun,
    Pick,
    Reply,
    ToolCall,
    ToolResult,
    connect_tools,
    grep,
    ollama_message,
    ollama_tool_chat,
)
from code_recall.parse import parse_functions
from code_recall.search import Bm25
from code_recall.server import create_server
from evals.agent import score_run

SESSIONS = """\
def open_session(app, request):
    cookie = request.cookies.get(app.session_cookie_name)
    return app.load_session(cookie)


class Session:
    def save(self, response):
        response.set_cookie(self.cookie_name, self.dump())
"""


def stored(path: str, source: str) -> list[store.StoredFunction]:
    return [
        store.StoredFunction(
            f.path, f.qualname, f.start, f.end, f.source, store.code_tokens(f.source)
        )
        for f in parse_functions(path, source.encode("utf-8"))
    ]


FUNCTIONS = stored("app/sessions.py", SESSIONS)
SERVER = create_server("app.git", "abc123", FUNCTIONS, Bm25(FUNCTIONS).search)


# grep


def test_grep_finds_lines_ignoring_case_with_path_function_and_line():
    result = grep(FUNCTIONS, {"pattern": "COOKIE"})

    assert not result.is_error
    assert result.text.split("\n") == [
        "3 lines contain 'COOKIE':",
        "app/sessions.py (open_session) line 2: cookie = request.cookies.get(app.session_cookie_name)",
        "app/sessions.py (open_session) line 3: return app.load_session(cookie)",
        "app/sessions.py (Session.save) line 8: response.set_cookie(self.cookie_name, self.dump())",
    ]


def test_grep_matches_text_literally():
    assert grep(FUNCTIONS, {"pattern": "set_cookie("}).text.startswith("1 lines contain")
    assert grep(FUNCTIONS, {"pattern": "set.cookie"}).text == "No line contains 'set.cookie'."


def test_grep_shows_at_most_the_first_lines_and_says_how_many_matched():
    many = stored("app/many.py", "".join(f"def f{i}():\n    return 'x'\n\n" for i in range(30)))

    lines = grep(many, {"pattern": "return"}).text.split("\n")

    assert lines[0] == f"30 lines contain 'return'. The first {GREP_MAX_LINES}:"
    assert len(lines) == 1 + GREP_MAX_LINES
    assert lines[1] == "app/many.py (f0) line 2: return 'x'"


def test_grep_reports_a_missing_pattern_as_an_error():
    for arguments in [{}, {"pattern": " "}, {"pattern": 3}]:
        result = grep(FUNCTIONS, arguments)
        assert result.is_error
        assert result.text.startswith("Error executing tool grep:")


# connect_tools


def connect_and_call(offered: list[str], calls: list[tuple[str, dict]]):
    async def go():
        async with Client(SERVER) as client:
            tools, call_tool = await connect_tools(client, FUNCTIONS, offered)
            return tools, [await call_tool(name, arguments) for name, arguments in calls]

    return anyio.run(go)


def test_each_setup_offers_its_tools_and_submit_answer_last():
    for offered in SETUPS.values():
        tools, _ = connect_and_call(offered, [])
        assert [t["name"] for t in tools] == [*offered, "submit_answer"]
        assert tools[-1] == SUBMIT_ANSWER
        assert {"name", "description", "parameters"} <= set(tools[0])
    tools, _ = connect_and_call(SETUPS["both"], [])
    assert tools[0] == GREP
    assert tools[1]["parameters"]["required"] == ["query"]  # search_code's schema, from the server


def test_server_tools_go_through_the_mcp_client():
    _, (hits, source) = connect_and_call(
        SETUPS["search"],
        [
            ("search_code", {"query": "save the cookie", "limit": 1}),
            ("get_function", {"path": "app/sessions.py", "name": "Session.save"}),
        ],
    )

    assert not hits.is_error
    assert json.loads(hits.text)["name"] == "Session.save"
    assert json.loads(source.text)["source"].startswith("    def save(self, response):")


def test_a_server_error_comes_back_as_an_error_result():
    _, (result,) = connect_and_call(
        SETUPS["search"], [("get_function", {"path": "app/sessions.py", "name": "save"})]
    )
    assert result.is_error
    assert "no function 'save'" in result.text


def test_a_tool_the_setup_doesnt_offer_never_runs():
    _, results = connect_and_call(
        SETUPS["grep"], [("search_code", {"query": "cookie"}), ("delete_files", {})]
    )
    assert results == [
        ToolResult("Unknown tool: search_code", True),
        ToolResult("Unknown tool: delete_files", True),
    ]


def test_grep_runs_in_the_agent():
    _, (result,) = connect_and_call(SETUPS["grep"], [("grep", {"pattern": "dump"})])
    assert result.text.startswith("1 lines contain 'dump':")


# Ollama


def test_messages_take_ollamas_shape():
    assistant = {
        "role": "assistant",
        "content": "",
        "tool_calls": [{"name": "grep", "arguments": {"pattern": "cookie"}}],
    }
    assert ollama_message(assistant) == {
        "role": "assistant",
        "content": "",
        "tool_calls": [{"function": {"name": "grep", "arguments": {"pattern": "cookie"}}}],
    }
    tool = {"role": "tool", "name": "grep", "content": "No line contains 'x'."}
    assert ollama_message(tool) == {
        "role": "tool",
        "tool_name": "grep",
        "content": "No line contains 'x'.",
    }
    user = {"role": "user", "content": "Fix the cookie"}
    assert ollama_message(user) == user


def fake_ollama(monkeypatch, response: dict) -> list[dict]:
    """Replace the HTTP call to Ollama; returns the list the sent bodies go into."""
    sent = []

    def fake_urlopen(request, timeout):
        sent.append(json.loads(request.data.decode("utf-8")))
        return io.BytesIO(json.dumps(response).encode("utf-8"))

    monkeypatch.setattr(ask_module.urllib.request, "urlopen", fake_urlopen)
    return sent


def test_ollama_gets_the_tools_and_the_settings(monkeypatch):
    sent = fake_ollama(monkeypatch, {"message": {"content": "hi"}, "done_reason": "stop"})

    ollama_tool_chat("llama3.1:8b")([{"role": "user", "content": "Fix it"}], [GREP])

    (body,) = sent
    assert body["model"] == "llama3.1:8b"
    assert body["tools"] == [{"type": "function", "function": GREP}]
    assert body["messages"] == [{"role": "user", "content": "Fix it"}]
    assert body["truncate"] is False
    assert body["stream"] is False
    assert body["options"]["num_ctx"] == CONTEXT_TOKENS
    assert body["options"]["temperature"] == 0


def test_ollamas_reply_becomes_a_reply_with_tool_calls(monkeypatch):
    fake_ollama(
        monkeypatch,
        {
            "message": {
                "content": "",
                "tool_calls": [{"function": {"name": "grep", "arguments": {"pattern": "x"}}}],
            },
            "done_reason": "stop",
            "prompt_eval_count": 600,
            "eval_count": 20,
            "eval_duration": 7_500_000_000,
        },
    )

    reply = ollama_tool_chat()([{"role": "user", "content": "Fix it"}], [GREP])

    assert reply.text == ""
    assert reply.tool_calls == [ToolCall("grep", {"pattern": "x"})]
    assert (reply.prompt_tokens, reply.output_tokens) == (600, 20)
    assert reply.timings["eval_duration"] == 7.5


def test_a_reply_cut_off_at_the_token_limit_is_an_error(monkeypatch):
    fake_ollama(monkeypatch, {"message": {"content": "..."}, "done_reason": "length"})
    with pytest.raises(RuntimeError, match="cut off"):
        ollama_tool_chat()([{"role": "user", "content": "Fix it"}], [])


# score_run


def test_a_run_is_scored_on_its_submitted_answer():
    run = AgentRun(
        answer=[Pick("a.py", "f", "r"), Pick("a.py", "g", "r")],
        stop="submitted",
        calls=[
            (ToolCall("grep", {"pattern": "x"}), ToolResult("no", True)),
            (ToolCall("submit_answer", {}), ToolResult("Answer submitted.")),
        ],
        messages=[
            {"role": "user", "content": "Fix"},
            {"role": "tool", "name": "grep", "content": "no"},
            {"role": "tool", "name": "submit_answer", "content": "Answer submitted."},
        ],
        replies=[Reply("", [], 100, 10), Reply("", [], 50, 5)],
    )

    row = score_run("c1", "grep", {"a.py::g", "b.py::h"}, run, None, 12.34)

    assert row["answer"] == ["a.py::f", "a.py::g"]
    assert row["recall@5"] == 0.5
    assert row["rr"] == 0.5
    assert row["tool_calls"] == ["grep", "submit_answer"]
    assert row["tool_errors"] == 1
    assert (row["prompt_tokens"], row["output_tokens"]) == (150, 15)
    assert row["seconds"] == 12.3


def test_a_crashed_run_scores_zero():
    run = AgentRun(stop="crash", messages=[{"role": "tool", "name": "grep", "content": "x"}])

    row = score_run("c1", "grep", {"a.py::g"}, run, "RuntimeError: boom", 3.0)

    assert (row["recall@5"], row["rr"], row["stop"]) == (0.0, 0.0, "crash")
    assert row["tool_calls"] == ["grep"]
    assert row["tool_errors"] is None
    assert row["error"] == "RuntimeError: boom"

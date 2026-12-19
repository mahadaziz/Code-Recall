"""The agent's loop, with a scripted model and fake tools, so the tests need
neither Ollama nor the MCP server."""

import copy
import json

import anyio
import pytest

from code_recall.agent import (
    MAX_CALLS,
    MAX_PICKS,
    SUBMIT,
    SUBMIT_ANSWER,
    SUBMITTED,
    SYSTEM,
    BadSubmission,
    Pick,
    Reply,
    ToolCall,
    ToolResult,
    check_submission,
    run_agent,
)

QUESTION = "Fix the session cookie not being saved"
TOOLS = [{"name": "search_code", "description": "...", "parameters": {}}, SUBMIT_ANSWER]
SAVE = ("app/sessions.py", "save_session")
OPEN = ("app/sessions.py", "open_session")


def search(query: str) -> ToolCall:
    return ToolCall("search_code", {"query": query})


def read(path: str, name: str) -> ToolCall:
    return ToolCall("get_function", {"path": path, "name": name})


def submit(*functions: tuple[str, str]) -> ToolCall:
    return ToolCall(
        SUBMIT, {"functions": [{"path": p, "name": n, "reason": "it saves"} for p, n in functions]}
    )


def says(*calls: ToolCall, text: str = "") -> Reply:
    return Reply(text, list(calls))


def as_message(call: ToolCall) -> dict:
    """A tool call as it appears inside an assistant message."""
    return {"name": call.name, "arguments": call.arguments}


class FakeModel:
    """Replies from a script, one reply per turn, and keeps a copy of what it was sent."""

    def __init__(self, *replies: Reply):
        self.script = list(replies)
        self.sent = []  # (messages, tools) for each turn

    def __call__(self, messages: list[dict], tools: list[dict]) -> Reply:
        self.sent.append((copy.deepcopy(messages), tools))
        assert self.script, "the loop asked the model again after the run should have ended"
        return self.script.pop(0)


class FakeTools:
    """Runs no real tool: records each call and returns a fixed result for each tool name."""

    def __init__(self, results: dict[str, ToolResult] | None = None):
        self.results = results or {}
        self.calls = []

    async def __call__(self, name: str, arguments: dict) -> ToolResult:
        self.calls.append((name, arguments))
        return self.results.get(name, ToolResult(f"{name} found something"))


def run(model: FakeModel, tools: FakeTools | None = None):
    return anyio.run(run_agent, QUESTION, TOOLS, tools or FakeTools(), model)


# run_agent


def test_a_submitted_answer_ends_the_run():
    first = says(search("save session cookie"))
    second = says(submit(SAVE, OPEN))
    tools = FakeTools()

    result = run(FakeModel(first, second), tools)

    assert result.stop == "submitted"
    assert result.answer == [Pick(*SAVE, "it saves"), Pick(*OPEN, "it saves")]
    assert tools.calls == [("search_code", {"query": "save session cookie"})]
    assert [call.name for call, _ in result.calls] == ["search_code", SUBMIT]
    assert result.replies == [first, second]


def test_the_conversation_starts_with_the_rules_and_the_question():
    model = FakeModel(says(submit(SAVE)))
    run(model)

    messages, tools = model.sent[0]
    assert messages == [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": QUESTION},
    ]
    assert tools == TOOLS


def test_the_model_sees_its_own_calls_and_each_result():
    model = FakeModel(
        says(search("session cookie"), text="Let me search."),
        says(read(*SAVE)),
        says(submit(SAVE)),
    )
    tools = FakeTools({"search_code": ToolResult("[hits]"), "get_function": ToolResult("[source]")})
    run(model, tools)

    messages, _ = model.sent[2]
    assert messages[2:] == [
        {
            "role": "assistant",
            "content": "Let me search.",
            "tool_calls": [as_message(search("session cookie"))],
        },
        {"role": "tool", "name": "search_code", "content": "[hits]"},
        {"role": "assistant", "content": "", "tool_calls": [as_message(read(*SAVE))]},
        {"role": "tool", "name": "get_function", "content": "[source]"},
    ]
    assert [sent_tools for _, sent_tools in model.sent] == [TOOLS, TOOLS, TOOLS]


def test_the_run_keeps_the_whole_conversation():
    result = run(FakeModel(says(search("cookie")), says(submit(SAVE))))

    assert len(result.messages) == 6
    assert result.messages[:2] == [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": QUESTION},
    ]
    assert result.messages[-2:] == [
        {"role": "assistant", "content": "", "tool_calls": [as_message(submit(SAVE))]},
        {"role": "tool", "name": SUBMIT, "content": SUBMITTED},
    ]


def test_a_tool_error_goes_back_to_the_model_and_the_run_goes_on():
    error = ToolResult("no function 'run' in 'app.py'", is_error=True)
    model = FakeModel(says(read("app.py", "run")), says(submit(SAVE)))

    result = run(model, FakeTools({"get_function": error}))

    assert result.stop == "submitted"
    assert [r.is_error for _, r in result.calls] == [True, False]
    assert model.sent[1][0][-1] == {"role": "tool", "name": "get_function", "content": error.text}


def test_a_bad_submission_goes_back_to_the_model():
    too_many = submit(*[("app.py", f"f{i}") for i in range(MAX_PICKS + 1)])
    model = FakeModel(says(too_many), says(submit(SAVE)))
    tools = FakeTools()

    result = run(model, tools)

    assert result.stop == "submitted"
    assert result.answer == [Pick(*SAVE, "it saves")]
    _, first_result = result.calls[0]
    assert first_result.is_error
    assert f"at most {MAX_PICKS}" in first_result.text
    assert model.sent[1][0][-1] == {"role": "tool", "name": SUBMIT, "content": first_result.text}
    assert tools.calls == []  # submit_answer never reaches call_tool


def test_a_reply_without_a_tool_call_ends_the_run():
    result = run(FakeModel(says(text="It's save_session.")))

    assert result.stop == "no tool call"
    assert result.answer is None
    assert result.calls == []
    assert result.messages[-1] == {
        "role": "assistant",
        "content": "It's save_session.",
        "tool_calls": [],
    }


def test_the_run_stops_after_max_calls_without_an_answer():
    model = FakeModel(*[says(search(f"query {i}")) for i in range(MAX_CALLS)])
    tools = FakeTools()

    result = run(model, tools)  # FakeModel fails the test if asked for one more reply

    assert result.stop == "call limit"
    assert result.answer is None
    assert len(tools.calls) == MAX_CALLS
    assert len(result.calls) == MAX_CALLS


def test_submit_answer_counts_as_a_call_and_can_be_the_last():
    searches = [says(search(f"query {i}")) for i in range(MAX_CALLS - 1)]

    result = run(FakeModel(*searches, says(submit(SAVE))))

    assert result.stop == "submitted"
    assert len(result.calls) == MAX_CALLS


def test_a_bad_submission_as_the_last_call_leaves_no_answer():
    searches = [says(search(f"query {i}")) for i in range(MAX_CALLS - 1)]

    result = run(FakeModel(*searches, says(ToolCall(SUBMIT, {"functions": "save_session"}))))

    assert result.stop == "call limit"
    assert result.answer is None


def test_the_call_limit_can_stop_a_reply_halfway():
    searches = [says(search(f"query {i}")) for i in range(MAX_CALLS - 1)]
    last = says(search("one more"), submit(SAVE))
    tools = FakeTools()

    result = run(FakeModel(*searches, last), tools)

    assert result.stop == "call limit"
    assert result.answer is None
    assert tools.calls[-1] == ("search_code", {"query": "one more"})


def test_a_failed_call_counts_toward_the_limit():
    searches = [says(search(f"query {i}")) for i in range(MAX_CALLS - 1)]
    error = ToolResult("no function 'run' in 'app.py'", is_error=True)
    tools = FakeTools({"get_function": error})

    result = run(FakeModel(*searches, says(read("app.py", "run"), search("one more"))), tools)

    assert result.stop == "call limit"
    assert len(tools.calls) == MAX_CALLS
    assert tools.calls[-1] == ("get_function", {"path": "app.py", "name": "run"})


def test_a_repeated_call_ends_the_run_without_running():
    model = FakeModel(says(search("cookie")), says(search("session")), says(search("cookie")))
    tools = FakeTools()

    result = run(model, tools)

    assert result.stop == "repeated call"
    assert result.answer is None
    assert tools.calls == [
        ("search_code", {"query": "cookie"}),
        ("search_code", {"query": "session"}),
    ]
    assert len(result.calls) == 2


def test_a_repeat_inside_one_reply_also_ends_the_run():
    tools = FakeTools()

    result = run(FakeModel(says(search("cookie"), search("cookie"))), tools)

    assert result.stop == "repeated call"
    assert tools.calls == [("search_code", {"query": "cookie"})]


def test_repeating_a_failed_call_also_ends_the_run():
    bad = ToolCall(SUBMIT, {"functions": "save_session"})

    result = run(FakeModel(says(bad), says(bad)))

    assert result.stop == "repeated call"
    assert len(result.calls) == 1


def test_a_call_with_different_arguments_isnt_a_repeat():
    model = FakeModel(
        says(search("cookie")),
        says(ToolCall("search_code", {"query": "cookie", "limit": 10})),
        says(submit(SAVE)),
    )
    tools = FakeTools()

    result = run(model, tools)

    assert result.stop == "submitted"
    assert len(tools.calls) == 2


def test_calls_in_one_reply_run_in_order():
    model = FakeModel(says(search("cookie"), read(*SAVE)), says(submit(SAVE)))
    tools = FakeTools()

    run(model, tools)

    assert tools.calls == [
        ("search_code", {"query": "cookie"}),
        ("get_function", dict(zip(("path", "name"), SAVE))),
    ]
    messages, _ = model.sent[1]
    assert [m["role"] for m in messages[2:]] == ["assistant", "tool", "tool"]
    assert [m["name"] for m in messages[3:]] == ["search_code", "get_function"]


def test_calls_after_a_submission_in_the_same_reply_dont_run():
    tools = FakeTools()

    result = run(FakeModel(says(submit(SAVE), search("cookie"))), tools)

    assert result.stop == "submitted"
    assert tools.calls == []
    assert len(result.calls) == 1


def test_a_crash_in_a_tool_isnt_caught():
    async def broken(name: str, arguments: dict) -> ToolResult:
        raise RuntimeError("the server died")

    with pytest.raises(RuntimeError, match="the server died"):
        anyio.run(run_agent, QUESTION, TOOLS, broken, FakeModel(says(search("cookie"))))


# check_submission


def test_check_submission_returns_the_picks_in_order():
    picks = check_submission(submit(SAVE, OPEN).arguments)
    assert picks == [Pick(*SAVE, "it saves"), Pick(*OPEN, "it saves")]
    assert picks[0].id == "app/sessions.py::save_session"


def test_check_submission_accepts_an_empty_answer():
    assert check_submission({"functions": []}) == []


def test_check_submission_reads_a_list_sent_as_json_text():
    as_text = {"functions": json.dumps(submit(SAVE, OPEN).arguments["functions"])}
    assert check_submission(as_text) == check_submission(submit(SAVE, OPEN).arguments)
    assert check_submission({"functions": "[]"}) == []


def test_a_list_sent_as_text_is_submitted():
    as_text = ToolCall(SUBMIT, {"functions": json.dumps(submit(SAVE).arguments["functions"])})

    result = run(FakeModel(says(as_text)))

    assert result.stop == "submitted"
    assert result.answer == [Pick(*SAVE, "it saves")]


@pytest.mark.parametrize(
    "arguments, message",
    [
        ({}, '"functions" must be a list'),
        ({"functions": "save_session"}, '"functions" must be a list'),
        ({"functions": '{"path": "a.py"}'}, '"functions" must be a list'),
        ({"functions": '[{"path": "a.py"}]'}, "function 1 needs a non-empty name"),
        ({"functions": [{"path": "a.py", "name": "f", "reason": "r"}] * 6}, "at most 5"),
        ({"functions": ["a.py::f"]}, "function 1 must be an object"),
        ({"functions": [{"path": "a.py", "name": "f"}]}, "function 1 needs a non-empty reason"),
        ({"functions": [{"path": "a.py", "name": " ", "reason": "r"}]}, "needs a non-empty name"),
        ({"functions": [{"path": 3, "name": "f", "reason": "r"}]}, "needs a non-empty path"),
    ],
)
def test_check_submission_explains_what_is_wrong(arguments, message):
    with pytest.raises(BadSubmission, match=message):
        check_submission(arguments)

from types import SimpleNamespace as NS

import app.services.streaming as streaming


def chunk(content=None, tool_calls=None, finish_reason=None):
    return NS(choices=[NS(delta=NS(content=content, tool_calls=tool_calls), finish_reason=finish_reason)])


def tool_call(name, arguments, id="call_1"):
    return NS(id=id, function=NS(name=name, arguments=arguments))


class FakeStream:
    def __init__(self, chunks):
        self._chunks = chunks

    def __aiter__(self):
        return self._iter()

    async def _iter(self):
        for c in self._chunks:
            yield c


def fake_completions(responses):
    calls = []

    async def create(**kwargs):
        calls.append(kwargs)
        return FakeStream(responses[len(calls) - 1])

    return create, calls


async def test_tool_call_ending_with_stop_still_runs_the_search(monkeypatch):
    # Gemini ends a streamed tool call with finish_reason "stop".
    first = [
        chunk(tool_calls=[tool_call("search_documents", '{"query": "leetcode"}')]),
        chunk(finish_reason="stop"),
    ]
    second = [chunk(content="He solved 400 problems."), chunk(finish_reason="stop")]
    create, calls = fake_completions([first, second])
    monkeypatch.setattr(streaming.client.chat.completions, "create", create)
    searched = []
    monkeypatch.setattr(streaming, "search_documents", lambda q: searched.append(q) or "doc text")

    spoken = []

    async def on_text(text):
        spoken.append(text)

    result = await streaming.stream_rag_response("how many?", [], text_chunk_callback=on_text)

    assert searched == ["leetcode"]
    assert result["used_rag"] is True
    assert "".join(spoken) == "He solved 400 problems."
    assert len(calls) == 2


async def test_tool_call_ending_with_tool_calls_reason_still_works(monkeypatch):
    first = [
        chunk(tool_calls=[tool_call("search_documents", '{"query": "x"}')], finish_reason="tool_calls"),
    ]
    second = [chunk(content="ok")]
    create, _ = fake_completions([first, second])
    monkeypatch.setattr(streaming.client.chat.completions, "create", create)
    monkeypatch.setattr(streaming, "search_documents", lambda q: "doc")

    result = await streaming.stream_rag_response("q", [])

    assert result["used_rag"] is True
    assert result["answer"] == "ok"


async def test_search_results_are_sent_back_as_a_tool_message(monkeypatch):
    # A trailing "system" message makes Gemini reject the request ("Requests ending with a model turn").
    first = [chunk(tool_calls=[tool_call("search_documents", '{"query": "q"}')]), chunk(finish_reason="stop")]
    second = [chunk(content="answer")]
    create, calls = fake_completions([first, second])
    monkeypatch.setattr(streaming.client.chat.completions, "create", create)
    monkeypatch.setattr(streaming, "search_documents", lambda q: "doc")

    await streaming.stream_rag_response("q", [])

    followup = calls[1]["messages"]
    assistant, tool = followup[-2], followup[-1]
    assert assistant["role"] == "assistant"
    assert assistant["tool_calls"][0]["id"] == "call_1"
    assert assistant["tool_calls"][0]["function"] == {"name": "search_documents", "arguments": '{"query": "q"}'}
    assert tool == {"role": "tool", "tool_call_id": "call_1", "content": "Search Results: doc"}
    assert all(m["role"] != "system" for m in followup[1:])



async def test_parallel_tool_calls_all_run_and_share_one_assistant_message(monkeypatch):
    # Review finding: each named delta overwrote the previous call, so only the last search ran.
    first = [
        chunk(tool_calls=[tool_call("search_documents", '{"query": "education"}', id="call_a")]),
        chunk(tool_calls=[tool_call("search_documents", '{"query": "leetcode"}', id="call_b")]),
        chunk(finish_reason="stop"),
    ]
    second = [chunk(content="answer")]
    create, calls = fake_completions([first, second])
    monkeypatch.setattr(streaming.client.chat.completions, "create", create)
    searched = []
    monkeypatch.setattr(streaming, "search_documents", lambda q: searched.append(q) or f"doc about {q}")

    await streaming.stream_rag_response("q", [])

    assert sorted(searched) == ["education", "leetcode"]
    followup = calls[1]["messages"]
    assistant = followup[-3]
    assert [c["id"] for c in assistant["tool_calls"]] == ["call_a", "call_b"]
    assert followup[-2] == {"role": "tool", "tool_call_id": "call_a", "content": "Search Results: doc about education"}
    assert followup[-1] == {"role": "tool", "tool_call_id": "call_b", "content": "Search Results: doc about leetcode"}


async def test_arguments_split_across_deltas_are_joined(monkeypatch):
    first = [
        chunk(tool_calls=[tool_call("search_documents", '{"que')]),
        chunk(tool_calls=[NS(id=None, function=NS(name=None, arguments='ry": "x"}'))]),
    ]
    create, _ = fake_completions([first, [chunk(content="ok")]])
    monkeypatch.setattr(streaming.client.chat.completions, "create", create)
    searched = []
    monkeypatch.setattr(streaming, "search_documents", lambda q: searched.append(q) or "doc")

    await streaming.stream_rag_response("q", [])

    assert searched == ["x"]



class FakeWebSocket:
    def __init__(self):
        self.sent = []

    async def send_json(self, data):
        self.sent.append(data)


async def test_old_route_sends_generating_after_the_search_even_if_the_answer_then_fails(monkeypatch):
    # Review finding: "Generating answer" moved to the first answer text and vanished on the failure path.
    calls = []

    async def create(**kwargs):
        calls.append(kwargs)
        if len(calls) == 1:
            return FakeStream([chunk(tool_calls=[tool_call("search_documents", '{"query": "q"}')])])
        raise RuntimeError("429")

    monkeypatch.setattr(streaming.client.chat.completions, "create", create)
    monkeypatch.setattr(streaming, "search_documents", lambda q: "doc")
    ws = FakeWebSocket()

    result = await streaming.stream_rag_response("q", [], websocket=ws)

    assert [m.get("message", m["type"]) for m in ws.sent] == [
        "Processing your question...",
        "🔍 Searching documents...",
        "✨ Generating answer...",
        "Error: 429",
    ]
    assert result["error"] == "429"

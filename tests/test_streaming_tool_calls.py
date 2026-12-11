from types import SimpleNamespace as NS

import app.services.streaming as streaming


def chunk(content=None, tool_calls=None, finish_reason=None):
    return NS(choices=[NS(delta=NS(content=content, tool_calls=tool_calls), finish_reason=finish_reason)])


def tool_call(name, arguments):
    return NS(id="call_1", function=NS(name=name, arguments=arguments))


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

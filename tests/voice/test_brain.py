from types import SimpleNamespace as NS

import app.services.streaming as streaming
from app.voice.brain import VOICE_SYSTEM, Brain
from app.voice.events import Searching


def chunk(content=None, tool_calls=None):
    return NS(choices=[NS(delta=NS(content=content, tool_calls=tool_calls), finish_reason=None)])


def tool_call(query, id="call_1"):
    return NS(id=id, function=NS(name="search_documents", arguments=f'{{"query": "{query}"}}'))


class RanDry(BaseException):
    """Not an Exception, so Brain's error handling can't turn an unexpected extra call into a passing apology."""


class FakeLLM:
    def __init__(self, monkeypatch, *responses):
        self.responses = list(responses)
        self.calls = []
        monkeypatch.setattr(streaming.client.chat.completions, "create", self.create)

    async def create(self, **kwargs):
        self.calls.append({**kwargs, "messages": [dict(m) for m in kwargs["messages"]]})
        if not self.responses:
            raise RanDry(f"unexpected LLM call #{len(self.calls)}")
        chunks = self.responses.pop(0)

        async def stream():
            for c in chunks:
                yield c

        return stream()


async def collect(brain, text):
    return [e async for e in brain.respond(text)]


async def test_answer_without_search_streams_deltas_and_keeps_history(monkeypatch):
    llm = FakeLLM(monkeypatch, [chunk("Paris is "), chunk("the capital.")])
    brain = Brain()

    events = await collect(brain, "capital of France?")

    assert events == ["Paris is ", "the capital."]
    assert brain.history == [
        {"role": "user", "content": "capital of France?"},
        {"role": "assistant", "content": "Paris is the capital."},
    ]
    assert llm.calls[0]["messages"][0] == {"role": "system", "content": VOICE_SYSTEM}
    assert llm.calls[0]["reasoning_effort"] == "none"
    assert "reasoning_effort" not in (await _call_with(monkeypatch, None))


async def test_document_question_yields_searching_then_the_answer(monkeypatch):
    llm = FakeLLM(monkeypatch, [chunk(tool_calls=[tool_call("leetcode")])], [chunk("He solved 400 problems.")])
    searched = []
    monkeypatch.setattr(streaming, "search_documents", lambda q: searched.append(q) or "resume text")
    brain = Brain(reasoning_effort="low")

    events = await collect(brain, "how many problems?")

    assert events == [Searching(["leetcode"]), "He solved 400 problems."]
    # The user's words get a head-start search; "leetcode" shares no words with them, so it is searched too.
    assert sorted(searched) == ["how many problems?", "leetcode"]
    assert [m["role"] for m in brain.history] == ["user", "assistant", "tool", "assistant"]
    assert brain.history[-1] == {"role": "assistant", "content": "He solved 400 problems."}
    assert all(call["reasoning_effort"] == "low" for call in llm.calls)
    assert llm.calls[1]["messages"][0]["content"] == VOICE_SYSTEM


async def test_history_carries_into_the_next_turn(monkeypatch):
    llm = FakeLLM(monkeypatch, [chunk("Hi Rudraksh.")], [chunk("Rudraksh.")])
    brain = Brain()

    await collect(brain, "I'm Rudraksh")
    await collect(brain, "What's my name?")

    sent = llm.calls[1]["messages"]
    assert [m.get("content") for m in sent[1:]] == ["I'm Rudraksh", "Hi Rudraksh.", "What's my name?"]


async def test_a_reply_dropped_partway_is_kept_as_unfinished(monkeypatch):
    FakeLLM(monkeypatch, [chunk("First part. "), chunk("Second part.")])
    brain = Brain()

    stream = brain.respond("tell me")
    assert await anext(stream) == "First part. "
    await stream.aclose()

    assert brain.history[-1] == {"role": "assistant", "content": "First part.…"}


async def test_old_turns_are_dropped_whole_so_tool_results_stay_with_their_call(monkeypatch):
    brain = Brain(max_turns=2)
    for n in range(3):
        FakeLLM(monkeypatch, [chunk(tool_calls=[tool_call(f"q{n}", id=f"c{n}")])], [chunk(f"answer {n}")])
        monkeypatch.setattr(streaming, "search_documents", lambda q: "doc")
        await collect(brain, f"question {n}")

    roles = [m["role"] for m in brain.history]
    assert roles == ["user", "assistant", "tool", "assistant"] * 2
    assert brain.history[0] == {"role": "user", "content": "question 1"}


async def _call_with(monkeypatch, effort):
    llm = FakeLLM(monkeypatch, [chunk("ok")])
    await collect(Brain(reasoning_effort=effort), "hi")
    return llm.calls[0]


EMPTY = [NS(choices=[NS(delta=NS(content=None, tool_calls=None), finish_reason="stop")])]


async def test_an_empty_answer_is_asked_for_once_more(monkeypatch):
    # Seen live: Gemini sometimes streams only a "stop" with no text and no tool call.
    llm = FakeLLM(monkeypatch, EMPTY, [chunk("Paris.")])
    assert await collect(Brain(), "capital?") == ["Paris."]
    assert len(llm.calls) == 2


async def test_an_empty_answer_after_the_search_is_asked_for_once_more(monkeypatch):
    llm = FakeLLM(monkeypatch, [chunk(tool_calls=[tool_call("q")])], EMPTY, [chunk("It is 400.")])
    monkeypatch.setattr(streaming, "search_documents", lambda q: "doc")
    brain = Brain()

    assert await collect(brain, "how many?") == [Searching(["q"]), "It is 400."]
    assert len(llm.calls) == 3
    assert [m["role"] for m in llm.calls[2]["messages"]] == ["system", "user", "assistant", "tool"]


async def test_two_empty_answers_are_spoken_as_an_apology_not_silence(monkeypatch):
    from app.voice.brain import NO_ANSWER

    llm = FakeLLM(monkeypatch, EMPTY, EMPTY)
    brain = Brain()
    assert await collect(brain, "capital?") == [NO_ANSWER]
    assert len(llm.calls) == 2
    # Recorded, so the next request doesn't send two user messages in a row.
    assert brain.history == [{"role": "user", "content": "capital?"}, {"role": "assistant", "content": NO_ANSWER}]


async def test_an_llm_error_before_any_text_is_spoken_as_an_apology(monkeypatch):
    from app.voice.brain import NO_ANSWER

    async def quota_exceeded(**kwargs):
        raise RuntimeError("429 quota exceeded")

    monkeypatch.setattr(streaming.client.chat.completions, "create", quota_exceeded)
    brain = Brain()
    assert await collect(brain, "capital?") == [NO_ANSWER]
    assert brain.history == [{"role": "user", "content": "capital?"}, {"role": "assistant", "content": NO_ANSWER}]


async def test_an_llm_error_after_some_text_still_fails_the_reply(monkeypatch):
    import pytest

    async def create(**kwargs):
        async def stream():
            yield chunk("Half an ")
            raise RuntimeError("connection reset")

        return stream()

    monkeypatch.setattr(streaming.client.chat.completions, "create", create)
    brain = Brain()
    with pytest.raises(RuntimeError):
        await collect(brain, "capital?")
    assert brain.history[-1] == {"role": "assistant", "content": "Half an…"}


async def test_a_failure_after_the_search_still_leaves_history_ending_on_an_assistant_message(monkeypatch):
    from app.voice.brain import NO_ANSWER

    FakeLLM(monkeypatch, [chunk(tool_calls=[tool_call("q")])], EMPTY, EMPTY)
    monkeypatch.setattr(streaming, "search_documents", lambda q: "doc")
    brain = Brain()
    assert await collect(brain, "how many?") == [Searching(["q"]), NO_ANSWER]
    assert [m["role"] for m in brain.history] == ["user", "assistant", "tool", "assistant"]


async def test_max_turns_one_keeps_only_the_current_turn(monkeypatch):
    # Review finding: max_turns=1 raised IndexError.
    import pytest

    brain = Brain(max_turns=1)
    for n in range(3):
        FakeLLM(monkeypatch, [chunk(f"answer {n}")])
        await collect(brain, f"question {n}")
    assert brain.history == [{"role": "user", "content": "question 2"}, {"role": "assistant", "content": "answer 2"}]
    with pytest.raises(ValueError):
        Brain(max_turns=0)


async def test_after_barge_in_history_keeps_only_what_was_heard(monkeypatch):
    FakeLLM(monkeypatch, [chunk("First sentence. "), chunk("Second sentence. "), chunk("Third.")])
    brain = Brain()
    await collect(brain, "tell me")

    brain.heard("First sentence.…")

    assert brain.history == [{"role": "user", "content": "tell me"}, {"role": "assistant", "content": "First sentence.…"}]


async def test_barge_in_during_the_search_still_ends_history_on_an_assistant_message(monkeypatch):
    FakeLLM(monkeypatch, [chunk(tool_calls=[tool_call("q")])])
    monkeypatch.setattr(streaming, "search_documents", lambda q: "doc")
    brain = Brain()
    stream = brain.respond("how many?")
    assert await anext(stream) == Searching(["q"])
    await stream.aclose()  # the session closes the reply while the search runs

    brain.heard("Sure, let me check that for you.…")

    assert [m["role"] for m in brain.history] == ["user", "assistant"]
    assert brain.history[-1] == {"role": "assistant", "content": "Sure, let me check that for you.…"}



async def test_an_llm_that_never_answers_times_out_into_the_apology(monkeypatch):
    import asyncio

    from app.voice.brain import NO_ANSWER

    monkeypatch.setattr(streaming, "FIRST_CHUNK_TIMEOUT_S", 0.05)

    async def hangs(**kwargs):
        await asyncio.sleep(60)

    monkeypatch.setattr(streaming.client.chat.completions, "create", hangs)
    assert await asyncio.wait_for(collect(Brain(), "hi"), 2) == [NO_ANSWER]


class ClosableStream:
    def __init__(self, chunks, stall_after=None):
        self.chunks, self.stall_after, self.closed = chunks, stall_after, False

    def __aiter__(self):
        return self._iter()

    async def _iter(self):
        import asyncio

        for n, c in enumerate(self.chunks):
            if n == self.stall_after:
                await asyncio.sleep(60)
            yield c

    async def close(self):
        self.closed = True


async def test_a_stream_that_stalls_after_some_text_fails_the_reply_and_is_closed(monkeypatch):
    import asyncio

    import pytest

    monkeypatch.setattr(streaming, "STALL_TIMEOUT_S", 0.05)
    stream = ClosableStream([chunk("Half "), chunk("never")], stall_after=1)

    async def create(**kwargs):
        return stream

    monkeypatch.setattr(streaming.client.chat.completions, "create", create)
    with pytest.raises(streaming.LlmTimeout):
        await asyncio.wait_for(collect(Brain(), "hi"), 2)
    assert stream.closed


async def test_the_http_stream_is_closed_when_the_reply_is_dropped_early(monkeypatch):
    stream = ClosableStream([chunk("One. "), chunk("Two. "), chunk("Three.")])

    async def create(**kwargs):
        return stream

    monkeypatch.setattr(streaming.client.chat.completions, "create", create)
    reply = Brain().respond("hi")
    await anext(reply)
    await reply.aclose()  # barge-in
    assert stream.closed


async def test_the_first_chunk_limit_covers_the_request_and_the_first_chunk_together(monkeypatch):
    # Review finding: each got its own 10 s, so the user could wait 20 s.
    import asyncio

    from app.voice.brain import NO_ANSWER

    monkeypatch.setattr(streaming, "FIRST_CHUNK_TIMEOUT_S", 0.2)

    class SlowFirstChunk(ClosableStream):
        async def _iter(self):
            await asyncio.sleep(0.15)
            yield chunk("too late")

    async def slow_headers(**kwargs):
        await asyncio.sleep(0.15)
        return SlowFirstChunk([])

    monkeypatch.setattr(streaming.client.chat.completions, "create", slow_headers)
    assert await asyncio.wait_for(collect(Brain(), "hi"), 2) == [NO_ANSWER]



# --- Phase 7: head-start search -----------------------------------------------------------------------------


def test_a_query_is_close_enough_when_most_of_its_words_were_said():
    from app.services.streaming import close_enough

    assert close_enough("Rudraksh education", "What is Rudraksh's education background?")
    assert close_enough("Rudraksh education background", "what is rudraksh's education")
    # A follow-up: the model names who "his" is, which the user never said.
    assert not close_enough("Rudraksh projects", "what about his projects?")
    assert not close_enough("leetcode", "how many problems?")
    assert not close_enough("Rudraksh skills", "रुद्राक्ष के कौशल क्या हैं?")
    assert not close_enough("the", "the")  # nothing but stopwords
    # Hindi against Hindi: words must stay whole (vowel signs and virama included), not fall apart into letters.
    assert not close_enough("मोहन की शिक्षा", "राहुल की शिक्षा क्या है")
    assert close_enough("राहुल की शिक्षा", "राहुल की शिक्षा क्या है")


def slow_search(monkeypatch, delay):
    import time

    searched = []

    def search(q):
        searched.append(q)
        time.sleep(delay)
        return f"results for {q}"

    monkeypatch.setattr(streaming, "search_documents", search)
    return searched


class SlowLLM(FakeLLM):
    async def create(self, **kwargs):
        import asyncio

        await asyncio.sleep(0.3)  # Gemini's first call takes about as long as a search
        return await super().create(**kwargs)


async def test_a_close_query_reuses_the_head_start_and_answers_sooner(monkeypatch):
    import time

    SlowLLM(monkeypatch, [chunk(tool_calls=[tool_call("Rudraksh education")])], [chunk("B.Tech.")])
    searched = slow_search(monkeypatch, 0.3)
    brain = Brain()

    started = time.perf_counter()
    events = await collect(brain, "What is Rudraksh's education?")
    took = time.perf_counter() - started

    assert events == [Searching(["Rudraksh education"]), "B.Tech."]
    assert searched == ["What is Rudraksh's education?"]  # one search, started before the model asked
    assert brain.history[2]["content"] == "Search Results: results for What is Rudraksh's education?"
    assert took < 0.3 + 0.3 + 0.3 - 0.15  # two LLM calls; the search overlapped the first


async def test_a_follow_up_query_is_searched_as_the_model_wrote_it(monkeypatch):
    FakeLLM(monkeypatch, [chunk(tool_calls=[tool_call("Rudraksh projects")])], [chunk("Two.")])
    searched = slow_search(monkeypatch, 0)
    brain = Brain()

    await collect(brain, "what about his projects?")

    assert sorted(searched) == ["Rudraksh projects", "what about his projects?"]
    assert brain.history[2]["content"] == "Search Results: results for Rudraksh projects"


async def test_a_failed_head_start_falls_back_to_searching_the_query(monkeypatch):
    FakeLLM(monkeypatch, [chunk(tool_calls=[tool_call("Rudraksh education")])], [chunk("B.Tech.")])
    calls = []

    def search(q):
        calls.append(q)
        if len(calls) == 1:
            raise RuntimeError("embedding API 429")
        return "fresh results"

    monkeypatch.setattr(streaming, "search_documents", search)
    brain = Brain()

    assert await collect(brain, "Rudraksh education?") == [Searching(["Rudraksh education"]), "B.Tech."]
    assert brain.history[2]["content"] == "Search Results: fresh results"


async def test_an_answer_without_a_search_does_not_wait_for_the_head_start(monkeypatch):
    import time

    FakeLLM(monkeypatch, [chunk("Paris.")])
    slow_search(monkeypatch, 0.5)

    started = time.perf_counter()
    reply = Brain().respond("capital of France?")
    assert await anext(reply) == "Paris."
    await reply.aclose()
    assert time.perf_counter() - started < 0.3


# --- Usage: LLM tokens and embedding searches ---------------------------------------------------------------


def with_usage(c, prompt, completion):
    c.usage = NS(prompt_tokens=prompt, completion_tokens=completion)
    return c


async def test_llm_tokens_are_counted_from_the_last_running_total(monkeypatch):
    from app.services.usage import Meter

    llm = FakeLLM(monkeypatch, [with_usage(chunk("Paris "), 20, 1), with_usage(chunk("it is."), 20, 3)])
    monkeypatch.setattr(streaming, "search_documents", lambda q: "doc")
    meter = Meter(None, "s", "tester", {})
    assert await collect(Brain(meter=meter), "capital of France?") == ["Paris ", "it is."]

    used = meter.flush()
    assert used["llm_input_tokens"] == 20 and used["llm_output_tokens"] == 3  # not 40 and 4
    assert llm.calls[0]["stream_options"] == {"include_usage": True}


async def test_document_searches_count_their_embedding_tokens(monkeypatch):
    from app.services.usage import Meter

    monkeypatch.setattr(streaming, "search_documents", lambda q: "doc")

    async def embedding_tokens(query, question):
        # Slow, like Gemini: the head start is under way before the model decides (a search cancelled before
        # its thread starts makes no request, and correctly counts nothing).
        SlowLLM(monkeypatch, [chunk(tool_calls=[tool_call(query)])], [chunk("Answer.")])
        meter = Meter(None, "s", "tester", {})
        await collect(Brain(meter=meter), question)
        return meter.flush()["embedding_tokens"]

    # Reused head start: one embedding, of the user's words (~4 characters a token).
    assert await embedding_tokens("Rudraksh education", "What is Rudraksh's education?") == 29 / 4
    # A query the head start doesn't cover is searched too: both are counted.
    assert await embedding_tokens("Rudraksh projects", "what about his projects?") == (24 + 17) / 4


async def test_without_a_meter_nothing_extra_is_requested(monkeypatch):
    llm = FakeLLM(monkeypatch, [chunk("Hi.")])
    monkeypatch.setattr(streaming, "search_documents", lambda q: "doc")
    await collect(Brain(), "hi")
    assert "stream_options" not in llm.calls[0]


async def test_a_request_that_was_refused_counts_no_tokens(monkeypatch):
    # Review finding: a 429 from create() was still counted at the estimated prompt size.
    from app.services.usage import Meter

    async def refused(**kwargs):
        raise RuntimeError("429 quota exceeded")

    monkeypatch.setattr(streaming.client.chat.completions, "create", refused)
    meter = Meter(None, "s", "tester", {})
    await collect(Brain(meter=meter), "hi")
    assert "llm_input_tokens" not in meter.flush()

from collections.abc import AsyncIterator
from contextlib import aclosing

from openai import AsyncOpenAI
from app.config import settings
from app.services.rag import search_tool, search_documents
from app.voice.events import Searching
import json
import asyncio
import re
import logging
import time

log = logging.getLogger(__name__)

client = AsyncOpenAI(
    api_key=settings.OPENAI_API_KEY,
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/"
)


SYSTEM_INSTRUCTION = """You are a helpful AI assistant with access to a company knowledge base.
IMPORTANT: You have TWO capabilities:
1. GENERAL KNOWLEDGE - Answer from your training:
   ✓ Math, science, history, geography
   ✓ Programming concepts and explanations
   ✓ Common knowledge questions
2. KNOWLEDGE BASE - Search uploaded documents:
   ✓ Company-specific information
   ✓ Resume/personal details
   ✓ Document content
RULE: Answer directly if it's general knowledge. Only search for specific document/company info.
"""


EMPTY_ANSWER_ATTEMPTS = 2
# The OpenAI client waits up to 600 s by default. Free-tier Gemini took up to ~6 s for a first chunk in our
# measurements (docs/progress.md, Phase 4), so 10 s means it is stuck; the voice brain then apologises.
FIRST_CHUNK_TIMEOUT_S = 10.0
STALL_TIMEOUT_S = 10.0


class LlmTimeout(Exception):
    pass


# A head-start search on the user's own words is reused for the model's query when this share of the query's
# content words appear in the user's words. A follow-up like "what about his projects?" becomes a query with a
# name in it that the user never said, so it falls below this and is searched as the model wrote it.
REUSE_MIN_OVERLAP = 0.6
_STOPWORDS = frozenset(
    "a an the of in on at to for from by with about and or is are was were be been what which who whom whose "
    "how when where why do does did can could tell me my his her their its this that these those s "
    # Hindi: Sarvam writes Hindi speech in Devanagari.
    "की का के है हैं था थी क्या में से को ने और या कौन कैसे कब कहाँ कितना कितने उसका उसकी उसके उसने मेरा मेरी "
    "मेरे ये यह वह वो इस उस पर भी तो".split()
)


def _content_words(text: str) -> set[str]:
    # \w alone splits Devanagari words at vowel signs and virama (Unicode category M) into single letters.
    return {w for w in re.findall(r"[\w\u0900-\u097F]+", text.lower()) if w not in _STOPWORDS}


def close_enough(query: str, said: str) -> bool:
    words = _content_words(query)
    return bool(words) and len(words & _content_words(said)) / len(words) >= REUSE_MIN_OVERLAP


async def _stream(meter=None, **request) -> AsyncIterator:
    """client.chat.completions.create(stream=True) with a timeout on the first chunk and between chunks.

    Closes the HTTP response however it ends, including when the caller stops early (barge-in), so the
    connection isn't left streaming until garbage collection.
    """
    response = None
    first = True
    usage = None
    if meter is not None:
        request["stream_options"] = {"include_usage": True}
    loop = asyncio.get_running_loop()
    first_deadline = loop.time() + FIRST_CHUNK_TIMEOUT_S  # one limit across the request and the first chunk
    try:
        response = await asyncio.wait_for(client.chat.completions.create(**request), FIRST_CHUNK_TIMEOUT_S)
        chunks = aiter(response)
        while True:
            try:
                limit = max(0.0, first_deadline - loop.time()) if first else STALL_TIMEOUT_S
                chunk = await asyncio.wait_for(anext(chunks), limit)
            except StopAsyncIteration:
                return
            first = False
            # Gemini sends the running totals on every chunk, so the last one seen is the call's usage.
            usage = getattr(chunk, "usage", None) or usage
            yield chunk
    except TimeoutError:
        raise LlmTimeout(f"no first LLM chunk within {FIRST_CHUNK_TIMEOUT_S:.0f} s" if first else f"LLM stream stalled for {STALL_TIMEOUT_S:.0f} s") from None
    finally:
        close = getattr(response, "close", None)
        if close:
            await close()
        if meter is not None and response is not None:  # create() failing (e.g. 429) bills nothing
            _count_llm(meter, usage, request["messages"])


def _count_llm(meter, usage, messages: list) -> None:
    if usage is not None:
        meter.add("llm_input_tokens", usage.prompt_tokens or 0)
        meter.add("llm_output_tokens", usage.completion_tokens or 0)
    else:
        # Stopped before the first chunk (barge-in, timeout): the prompt was still sent. ~4 characters a token.
        meter.add("llm_input_tokens", sum(len(str(m.get("content") or "")) for m in messages) / 4)


def _counted_search(query: str, meter) -> str:
    """search_documents, counting its embedding (~4 characters a token). Runs in a worker thread."""
    if meter is not None:
        meter.add("embedding_tokens", max(1, len(query) / 4))
    return search_documents(query)


async def stream_answer(
    history: list,
    *,
    system: str = SYSTEM_INSTRUCTION,
    reasoning_effort: str | None = None,
    head_start: str | None = None,
    meter=None,
) -> AsyncIterator[str | Searching]:
    """Streams the answer to the conversation in `history` as text deltas.

    If the model calls search_documents, yields Searching, runs every search concurrently, appends the
    tool-call and tool messages to `history`, and streams the follow-up answer. The caller appends the
    final assistant message.

    `head_start` (the user's words) is searched while the first call runs; a tool query close to it reuses
    that result instead of waiting for a new search.
    """
    extra = {"reasoning_effort": reasoning_effort} if reasoning_effort else {}
    function_calls = []
    early = asyncio.create_task(asyncio.to_thread(_counted_search, head_start, meter)) if head_start else None
    try:
        async with aclosing(_answer(history, system, extra, function_calls, early, head_start, meter)) as answer:
            async for event in answer:
                yield event
    finally:
        if early and not early.done():
            early.cancel()  # the thread finishes its search anyway; only the wait is dropped
        if early:
            await asyncio.gather(early, return_exceptions=True)


async def _search(query: str, early: asyncio.Task | None, head_start: str | None, meter=None) -> tuple[str, bool]:
    """The results for `query`, and whether they came from the head start."""
    if early and close_enough(query, head_start):
        try:
            return await early, True
        except Exception:  # noqa: BLE001 - fall back to searching the query itself
            log.warning("head-start search failed; searching %r", query, exc_info=True)
    return await asyncio.to_thread(_counted_search, query, meter), False


async def _answer(history, system, extra, function_calls, early, head_start, meter) -> AsyncIterator[str | Searching]:
    # Gemini now and then streams nothing but a "stop" (docs/progress.md, Phase 4). Ask once more when a call
    # produced neither text nor a tool call; with nothing yielded yet, the retry can't repeat any text.
    for attempt in range(EMPTY_ANSWER_ATTEMPTS):
        wrote = False
        started = time.perf_counter()
        response = _stream(
            meter,
            model=settings.CHAT_MODEL,
            messages=[{"role": "system", "content": system}] + history,
            tools=[search_tool],
            tool_choice="auto",
            temperature=0.7,
            stream=True,
            **extra,
        )
        # aclosing: a consumer that stops early (barge-in) must close the HTTP stream now, not at GC.
        async with aclosing(response):
            async for chunk in response:
                delta = chunk.choices[0].delta if chunk.choices else None
                if not delta:
                    continue
                if delta.tool_calls:
                    for tc in delta.tool_calls:
                        # A delta with a name starts a new call (Gemini sends index=None, so index can't key them);
                        # argument-only deltas continue the latest one.
                        if tc.function and tc.function.name:
                            function_calls.append({
                                "id": tc.id,
                                "name": tc.function.name,
                                "arguments": "",
                                # Gemini returns a thought signature here and expects it back with the tool call.
                                "extra_content": getattr(tc, "extra_content", None),
                            })
                        if tc.function and tc.function.arguments and function_calls:
                            function_calls[-1]["arguments"] += tc.function.arguments
                if delta.content:
                    wrote = True
                    yield delta.content
        log.info("LLM call 1: %.0f ms (%s)", (time.perf_counter() - started) * 1000, "tool call" if function_calls else "text" if wrote else "empty")
        if wrote or function_calls:
            break
        log.warning("Gemini sent an empty answer (attempt %d)", attempt + 1)

    # Calls are collected without looking at finish_reason: Gemini ends a tool call with "stop", not "tool_calls".
    function_calls = [fc for fc in function_calls if fc["name"] == "search_documents"]
    if not function_calls:
        return

    queries = [(json.loads(fc["arguments"]) if fc["arguments"] else {}).get("query", "") for fc in function_calls]
    yield Searching(queries)
    started = time.perf_counter()
    searched = await asyncio.gather(*(_search(q, early, head_start, meter) for q in queries))
    results = [r for r, _ in searched]
    reused = sum(1 for _, from_head_start in searched if from_head_start)
    log.info("search: %.0f ms for %d queries (%d from the head start)", (time.perf_counter() - started) * 1000, len(queries), reused)

    # One assistant message carries every call, then one tool message answers each.
    tool_calls = []
    for fc in function_calls:
        tool_call = {
            "id": fc["id"],
            "type": "function",
            "function": {"name": fc["name"], "arguments": fc["arguments"] or "{}"},
        }
        if fc.get("extra_content"):
            tool_call["extra_content"] = fc["extra_content"]
        tool_calls.append(tool_call)
    history.append({"role": "assistant", "content": None, "tool_calls": tool_calls})
    for fc, search_results in zip(function_calls, results):
        history.append({"role": "tool", "tool_call_id": fc["id"], "content": f"Search Results: {search_results}"})

    for attempt in range(EMPTY_ANSWER_ATTEMPTS):
        wrote = False
        started = time.perf_counter()
        response_stream = _stream(
            meter,
            model=settings.CHAT_MODEL,
            messages=[{"role": "system", "content": system}] + history,
            temperature=0.7,
            stream=True,
            **extra,
        )
        first_chunk_logged = False
        async with aclosing(response_stream):
            async for chunk in response_stream:
                if not first_chunk_logged:
                    first_chunk_logged = True
                    log.info("LLM call 2: first chunk after %.0f ms", (time.perf_counter() - started) * 1000)
                delta = chunk.choices[0].delta if chunk.choices else None
                if delta and delta.content:
                    wrote = True
                    yield delta.content
        if wrote:
            break
        log.warning("Gemini sent an empty answer after the search (attempt %d)", attempt + 1)

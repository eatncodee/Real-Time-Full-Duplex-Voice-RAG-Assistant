from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import aclosing

from openai import AsyncOpenAI
from app.config import settings
from app.services.rag import search_tool, search_documents
from app.voice.events import Searching
import json
import asyncio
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


async def _stream(**request) -> AsyncIterator:
    """client.chat.completions.create(stream=True) with a timeout on the first chunk and between chunks.

    Closes the HTTP response however it ends, including when the caller stops early (barge-in), so the
    connection isn't left streaming until garbage collection.
    """
    response = None
    first = True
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
            yield chunk
    except TimeoutError:
        raise LlmTimeout(f"no first LLM chunk within {FIRST_CHUNK_TIMEOUT_S:.0f} s" if first else f"LLM stream stalled for {STALL_TIMEOUT_S:.0f} s") from None
    finally:
        close = getattr(response, "close", None)
        if close:
            await close()


async def stream_answer(
    history: list,
    *,
    system: str = SYSTEM_INSTRUCTION,
    reasoning_effort: str | None = None,
    after_search: Callable[[], Awaitable[None]] | None = None,
) -> AsyncIterator[str | Searching]:
    """Streams the answer to the conversation in `history` as text deltas.

    If the model calls search_documents, yields Searching, runs every search concurrently, appends the
    tool-call and tool messages to `history`, and streams the follow-up answer. The caller appends the
    final assistant message. `after_search` runs once the searches finish, before the follow-up call.
    """
    extra = {"reasoning_effort": reasoning_effort} if reasoning_effort else {}
    function_calls = []
    # Gemini now and then streams nothing but a "stop" (docs/progress.md, Phase 4). Ask once more when a call
    # produced neither text nor a tool call; with nothing yielded yet, the retry can't repeat any text.
    for attempt in range(EMPTY_ANSWER_ATTEMPTS):
        wrote = False
        started = time.perf_counter()
        response = _stream(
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
    results = await asyncio.gather(*(asyncio.to_thread(search_documents, q) for q in queries))
    log.info("search: %.0f ms for %d queries", (time.perf_counter() - started) * 1000, len(queries))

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
    if after_search:
        await after_search()

    for attempt in range(EMPTY_ANSWER_ATTEMPTS):
        wrote = False
        started = time.perf_counter()
        response_stream = _stream(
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


async def stream_rag_response(user_message: str, conversation_history: list | None = None, websocket=None, text_chunk_callback=None):
    """The old WebSocket route's wrapper around stream_answer."""
    if conversation_history is None:
        conversation_history = []
    try:
        if websocket:
            await websocket.send_json({"type": "status", "message": "Processing your question..."})

        answer = ""
        used_rag = False

        async def generating() -> None:
            if websocket:
                await websocket.send_json({"type": "status", "message": "✨ Generating answer..."})

        async for event in stream_answer(conversation_history, after_search=generating):
            if isinstance(event, Searching):
                used_rag = True
                answer = ""  # the history keeps only the answer given after the search, as before
                if websocket:
                    await websocket.send_json({"type": "status", "message": "🔍 Searching documents..."})
                continue
            answer += event
            if websocket:
                await websocket.send_json({"type": "answer", "chunk": event})
            if text_chunk_callback:
                await text_chunk_callback(event)

        conversation_history.append({"role": "assistant", "content": answer})
        if websocket:
            await websocket.send_json({"type": "done", "used_rag": used_rag, "conversation_history": conversation_history})
        return {"answer": answer, "used_rag": used_rag, "conversation_history": conversation_history}

    except Exception as e:
        error_message = f"Error: {str(e)}"
        if websocket:
            await websocket.send_json({"type": "error", "message": error_message})
        return {"answer": error_message, "used_rag": False, "error": str(e)}

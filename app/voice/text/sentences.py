"""Turns a stream of LLM text deltas into chunks for streaming TTS.

Ported from Trovex's createSentenceProcessor, with three changes:
- punctuation at the very end of the buffer is not a boundary yet, so "3." + "14" never splits;
- the first chunk of a reply may end at a clause break (",", ";", ":") once it has a few words,
  so the first audio starts sooner;
- a chunk is forced out at a clause or word boundary after max_words, so a long run-on sentence
  can't hold up the audio.
"""

import re

SENTENCE_ENDS = ".!?।"
CLAUSE_BREAKS = ",;:"
# Quotes, brackets and markdown that may close a sentence: `**Yes.** Next` and `"Hi." Then` still split.
CLOSERS = "\"'”’)]*_`"
# "no." and "etc." are left out on purpose: they end sentences ("No. He hasn't") more often than not.
ABBREVIATIONS = {"e.g.", "i.e.", "vs.", "mr.", "mrs.", "ms.", "dr.", "prof.", "st."}
_INITIALS = re.compile(r"^(?:[a-z]\.){2,}$")  # U.S., a.m.
_LIST_MARKER = re.compile(r"^\(?\d+[.)]$")


class SentenceChunker:
    def __init__(self, first_chunk_min_words: int = 4, max_words: int = 25):
        self._first_chunk_min_words = first_chunk_min_words
        self._max_words = max_words
        self._buffer = ""
        self._emitted_any = False

    def push(self, text: str) -> list[str]:
        self._buffer += text
        chunks = []
        while (end := self._next_boundary()) is not None:
            chunk = self._buffer[:end].strip()
            self._buffer = self._buffer[end:]
            if chunk:
                chunks.append(chunk)
                self._emitted_any = True
        return chunks

    def flush(self) -> list[str]:
        chunk = self._buffer.strip()
        self._buffer = ""
        self._emitted_any = False
        return [chunk] if chunk else []

    def _next_boundary(self) -> int | None:
        buffer = self._buffer
        for i, char in enumerate(buffer):
            if char == "\n":
                return i + 1
            if char in SENTENCE_ENDS:
                end = _skip_closers(buffer, i + 1)
                if _space_at(buffer, end) and not self._is_false_end(buffer[: i + 1]):
                    return end
            if (
                char in CLAUSE_BREAKS
                and _space_at(buffer, i + 1)
                and not self._emitted_any
                and _word_count(buffer[: i + 1]) >= self._first_chunk_min_words
            ):
                return i + 1
        if _word_count(buffer) > self._max_words:
            return self._forced_boundary()
        return None

    def _forced_boundary(self) -> int:
        words = list(re.finditer(r"\S+", self._buffer))
        limit = words[self._max_words - 1].end()
        # Only a clause break followed by a space, so "1,000" and "10:30" are never cut.
        clauses = [i for i in range(limit) if self._buffer[i] in CLAUSE_BREAKS and _space_at(self._buffer, i + 1)]
        if clauses and _word_count(self._buffer[: clauses[-1] + 1]) >= self._first_chunk_min_words:
            return clauses[-1] + 1
        return limit

    @staticmethod
    def _is_false_end(text: str) -> bool:
        """text is the buffer up to the punctuation; the buffer starts right after the previous boundary."""
        words = text.split()
        if not words:
            return True
        last_word = words[-1].lstrip("\"'“‘([*_`").lower()
        is_list_marker = len(words) == 1 and _LIST_MARKER.match(last_word)
        return last_word in ABBREVIATIONS or bool(_INITIALS.match(last_word)) or bool(is_list_marker)


def _word_count(text: str) -> int:
    return len(text.split())


def _skip_closers(text: str, start: int) -> int:
    while start < len(text) and text[start] in CLOSERS:
        start += 1
    return start


def _space_at(text: str, index: int) -> bool:
    return index < len(text) and text[index].isspace()

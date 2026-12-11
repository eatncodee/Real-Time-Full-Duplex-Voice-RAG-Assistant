"""Turns a stream of LLM text deltas into chunks for streaming TTS.

Ported from Trovex's createSentenceProcessor, with three changes:
- punctuation at the very end of the buffer is not a boundary yet, so "3." + "14" never splits;
- the first chunk of a reply may end at a clause break (",", ";", ":") once it has a few words,
  so the first audio starts sooner;
- a chunk is forced out at a clause or word boundary after max_words, so a long run-on sentence
  can't hold up the audio.
"""

import re

SENTENCE_ENDS = ".!?।\n"
CLAUSE_BREAKS = ",;:"
ABBREVIATIONS = {"e.g.", "i.e.", "etc.", "vs.", "mr.", "mrs.", "ms.", "dr.", "prof.", "st.", "no."}
_NUMBERED_ITEM = re.compile(r"^\(?\d+[.)]$")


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
            followed_by_space = i + 1 < len(buffer) and buffer[i + 1].isspace()
            if char in SENTENCE_ENDS and followed_by_space and not self._is_false_end(buffer[: i + 1]):
                return i + 1
            if (
                char in CLAUSE_BREAKS
                and followed_by_space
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
        clause = max(self._buffer.rfind(c, 0, limit) for c in CLAUSE_BREAKS)
        if clause != -1 and _word_count(self._buffer[: clause + 1]) >= self._first_chunk_min_words:
            return clause + 1
        return limit

    @staticmethod
    def _is_false_end(text: str) -> bool:
        last_word = text.split()[-1].lower() if text.split() else ""
        return last_word in ABBREVIATIONS or bool(_NUMBERED_ITEM.match(last_word))


def _word_count(text: str) -> int:
    return len(text.split())

"""Silero VAD v5 (ONNX) for 16 kHz mono Int16 audio: finds where the user starts and stops speaking.

Port of Trovex's vad/silero.ts with two differences:
- Each 512-sample chunk goes in with the previous 64 samples in front, as Silero's own wrapper does. Trovex
  feeds bare chunks; on our clips that splits one sentence into several bursts (docs/progress.md, Phase 3).
- It runs on the event loop instead of a worker thread: one chunk takes ~0.2 ms for 32 ms of audio.

The model file is silero_vad.onnx from https://github.com/snakers4/silero-vad (MIT), the same file Trovex ships.
"""

from dataclasses import dataclass
from enum import Enum
from functools import cache
from pathlib import Path

import numpy as np
import onnxruntime as ort

from app.voice.stt.base import SAMPLE_RATE

MODEL_PATH = Path(__file__).with_name("silero_vad.onnx")
CHUNK = 512
CONTEXT = 64
CHUNK_MS = CHUNK * 1000 // SAMPLE_RATE


class VadEventType(Enum):
    START = "start"
    END = "end"


@dataclass(frozen=True)
class VadEvent:
    type: VadEventType
    at_ms: float  # position in the audio given since the last reset()


def load_model() -> None:
    """Loads the model now, so the first user's first frame doesn't pay for it on the event loop."""
    _model()


@cache
def _model() -> ort.InferenceSession:
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    return ort.InferenceSession(str(MODEL_PATH), sess_options=options, providers=["CPUExecutionProvider"])


class SileroVad:
    def __init__(self, *, threshold: float = 0.5, silence_ms: int = 700):
        # silence_ms must stay above 500: SarvamStreamingRecognizer.finalize() relies on it (see its comment).
        self.threshold = threshold
        # Like Silero's VADIterator: silence starts at the first chunk below threshold - 0.15, and END comes
        # silence_ms after that unless a chunk reaches threshold again. Chunks in between count as silence time.
        self.silence_threshold = threshold - 0.15
        self.silence_ms = silence_ms
        self._sr = np.array(SAMPLE_RATE, dtype=np.int64)
        self.reset()

    def reset(self) -> None:
        self._state = np.zeros((2, 1, 128), dtype=np.float32)
        self._context = np.zeros(CONTEXT, dtype=np.float32)
        self._pending = np.zeros(0, dtype=np.float32)
        self._chunks_seen = 0
        self._silence_started: int | None = None  # chunk index
        self.speaking = False
        # Milliseconds of speech-level chunks since the last silent one (in-between chunks neither add nor reset).
        # Barge-in waits for this, not START: a cough is one START, but not 300 ms of voice.
        self.voiced_ms = 0

    def process(self, pcm: bytes) -> list[VadEvent]:
        """Feeds audio of any length. Returns the starts and ends it completes."""
        samples = np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0
        self._pending = np.concatenate([self._pending, samples])
        events: list[VadEvent] = []
        while len(self._pending) >= CHUNK:
            chunk, self._pending = self._pending[:CHUNK], self._pending[CHUNK:]
            probability = self._probability(chunk)
            self._chunks_seen += 1
            end_ms = self._chunks_seen * CHUNK_MS
            if probability >= self.threshold:
                self.voiced_ms += CHUNK_MS
            elif probability < self.silence_threshold:
                self.voiced_ms = 0
            if probability >= self.threshold:
                self._silence_started = None
                if not self.speaking:
                    self.speaking = True
                    events.append(VadEvent(VadEventType.START, end_ms - CHUNK_MS))
            elif self.speaking:
                if self._silence_started is None and probability < self.silence_threshold:
                    self._silence_started = self._chunks_seen - 1
                if self._silence_started is not None and (self._chunks_seen - self._silence_started) * CHUNK_MS >= self.silence_ms:
                    self.speaking = False
                    self._silence_started = None
                    events.append(VadEvent(VadEventType.END, end_ms))
        return events

    def _probability(self, chunk: np.ndarray) -> float:
        x = np.concatenate([self._context, chunk])[np.newaxis, :]
        output, self._state = _model().run(None, {"input": x, "state": self._state, "sr": self._sr})
        self._context = chunk[-CONTEXT:]
        return float(output[0, 0])

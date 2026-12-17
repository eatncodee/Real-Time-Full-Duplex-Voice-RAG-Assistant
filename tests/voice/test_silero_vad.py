import wave
from pathlib import Path

import numpy as np
import pytest

from app.voice.vad.silero import SileroVad, VadEventType

CLIPS = Path(__file__).resolve().parents[2] / "latency_tests"
TWO_S_SILENCE = bytes(2 * 16000 * 2)


def clip(name: str) -> bytes:
    with wave.open(str(CLIPS / name), "rb") as wf:
        return wf.readframes(wf.getnframes())


def run(vad: SileroVad, pcm: bytes, frame_bytes: int = 640):
    events = []
    for i in range(0, len(pcm), frame_bytes):
        events += vad.process(pcm[i : i + frame_bytes])
    return [(e.type, e.at_ms) for e in events]


@pytest.mark.parametrize(
    ("name", "speech_starts_ms", "speech_ends_ms"),
    # Speech positions read off the clips' probability trace (docs/progress.md, Phase 3).
    [("golden_test.wav", 1056, 11104), ("golden_test_short.wav", 1056, 4992)],
)
def test_one_turn_gives_one_start_and_one_end_after_the_silence_window(name, speech_starts_ms, speech_ends_ms):
    events = run(SileroVad(silence_ms=700), clip(name) + TWO_S_SILENCE)

    assert [t for t, _ in events] == [VadEventType.START, VadEventType.END]
    assert abs(events[0][1] - speech_starts_ms) <= 64
    assert 700 <= events[1][1] - speech_ends_ms <= 700 + 3 * 32


def test_pauses_inside_a_sentence_do_not_end_the_turn():
    # golden_test.wav has ~350 ms pauses between clauses.
    events = run(SileroVad(silence_ms=500), clip("golden_test.wav") + TWO_S_SILENCE)
    assert [t for t, _ in events] == [VadEventType.START, VadEventType.END]


@pytest.mark.parametrize("frame_bytes", [2, 320, 640, 1000, 1024, 4096])
def test_frame_size_does_not_change_the_result(frame_bytes):
    pcm = clip("golden_test_short.wav") + TWO_S_SILENCE
    assert run(SileroVad(), pcm, frame_bytes) == run(SileroVad(), pcm, 640)


def test_silence_and_noise_floor_give_no_events():
    rng = np.random.default_rng(0)
    hiss = (rng.normal(0, 60, 16000 * 3)).astype(np.int16).tobytes()
    assert run(SileroVad(), TWO_S_SILENCE + hiss) == []


def test_reset_forgets_a_turn_in_progress():
    vad = SileroVad()
    speech = clip("golden_test_short.wav")
    run(vad, speech[: len(speech) // 2])
    assert vad.speaking

    vad.reset()

    assert not vad.speaking
    assert run(vad, speech + TWO_S_SILENCE) == run(SileroVad(), speech + TWO_S_SILENCE)


def test_two_turns_in_one_stream():
    vad = SileroVad()
    speech = clip("golden_test_short.wav")
    events = run(vad, speech + TWO_S_SILENCE + speech + TWO_S_SILENCE)
    assert [t for t, _ in events] == [VadEventType.START, VadEventType.END] * 2


def scripted(vad: SileroVad, probabilities):
    """Runs the VAD's state machine on given speech probabilities, one per 32 ms chunk."""
    values = iter(probabilities)
    vad._probability = lambda _chunk: next(values)
    events = vad.process(bytes(512 * 2 * len(probabilities)))
    return [(e.type, e.at_ms) for e in events]


SPEECH_P, BAND_P, SILENT_P = 0.9, 0.4, 0.1  # threshold 0.5, silence below 0.35


def test_in_between_chunks_neither_start_speech_nor_end_it_on_their_own():
    assert scripted(SileroVad(), [BAND_P] * 100) == []
    assert scripted(SileroVad(), [SPEECH_P] * 5 + [BAND_P] * 100) == [(VadEventType.START, 0)]


def test_silence_is_timed_from_its_first_chunk_even_through_in_between_chunks():
    # Review finding: band chunks used to pause the silence count, so END could come seconds late or never.
    events = scripted(SileroVad(silence_ms=704), [SPEECH_P] * 5 + [SILENT_P] + [BAND_P] * 100)
    assert events == [(VadEventType.START, 0), (VadEventType.END, (5 + 22) * 32)]


def test_speech_during_the_silence_window_cancels_it():
    events = scripted(SileroVad(silence_ms=704), [SPEECH_P] * 5 + [SILENT_P] * 10 + [SPEECH_P] + [SILENT_P] * 22)
    assert events == [(VadEventType.START, 0), (VadEventType.END, (5 + 10 + 1 + 22) * 32)]


def voiced_after(vad: SileroVad, probabilities):
    scripted(vad, probabilities)
    return vad.voiced_ms


def test_voiced_time_counts_speech_chunks_and_resets_on_silence():
    assert voiced_after(SileroVad(), [SPEECH_P] * 10) == 320
    assert voiced_after(SileroVad(), [SPEECH_P] * 5 + [BAND_P] * 3 + [SPEECH_P] * 5) == 320
    assert voiced_after(SileroVad(), [SPEECH_P] * 9 + [SILENT_P] + [SPEECH_P] * 2) == 64
    vad = SileroVad()
    voiced_after(vad, [SPEECH_P] * 10)
    vad.reset()
    assert vad.voiced_ms == 0

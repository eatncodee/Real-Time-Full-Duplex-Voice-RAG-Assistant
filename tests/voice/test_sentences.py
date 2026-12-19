from app.voice.text.sentences import SentenceChunker


def stream(chunker, deltas):
    out = []
    for delta in deltas:
        out += chunker.push(delta)
    return out + chunker.flush()


def test_splits_on_sentence_end_followed_by_space():
    chunker = SentenceChunker(first_chunk_min_words=99)
    assert stream(chunker, ["Hello there. How ", "are you? Fine"]) == ["Hello there.", "How are you?", "Fine"]


def test_punctuation_at_buffer_end_waits_for_the_next_delta():
    chunker = SentenceChunker(first_chunk_min_words=99)
    assert chunker.push("Pi is 3.") == []
    assert chunker.push("14 exactly. Next") == ["Pi is 3.14 exactly."]
    assert chunker.flush() == ["Next"]


def test_abbreviations_and_initials_do_not_split():
    chunker = SentenceChunker(first_chunk_min_words=99)
    out = stream(chunker, ["Use tools e.g. Python and Dr. Rao in the U.S. said so. Done"])
    assert out == ["Use tools e.g. Python and Dr. Rao in the U.S. said so.", "Done"]


def test_list_marker_at_the_start_of_a_line_does_not_split():
    chunker = SentenceChunker(first_chunk_min_words=99)
    assert stream(chunker, ["Skills:\n1. Python is strong. 2. Go"]) == ["Skills:", "1. Python is strong.", "2. Go"]


def test_real_sentence_ends_after_numbers_no_and_etc_split():
    # Review finding: these were treated as abbreviations or list markers.
    chunker = SentenceChunker(first_chunk_min_words=99)
    out = stream(chunker, ["He joined in 2024. He solved 400. No. Python, Go, etc. Done"])
    assert out == ["He joined in 2024.", "He solved 400.", "No.", "Python, Go, etc.", "Done"]


def test_sentence_end_followed_by_a_quote_bracket_or_markdown_splits():
    # Review finding: Gemini writes markdown, and "**Yes.** Next" never split.
    chunker = SentenceChunker(first_chunk_min_words=99)
    out = stream(chunker, ['**Haan.** He said "hi." Then (see above.) Next'])
    assert out == ["**Haan.**", 'He said "hi."', "Then (see above.)", "Next"]


def test_newline_is_a_boundary():
    chunker = SentenceChunker(first_chunk_min_words=99)
    assert stream(chunker, ["Skills:\n", "Python and Go"]) == ["Skills:", "Python and Go"]


def test_hindi_danda_is_a_sentence_end():
    chunker = SentenceChunker(first_chunk_min_words=99)
    assert stream(chunker, ["हाँ, वह अच्छे हैं। अगला"]) == ["हाँ, वह अच्छे हैं।", "अगला"]


def test_first_chunk_may_end_at_a_clause_break():
    chunker = SentenceChunker(first_chunk_min_words=4)
    out = stream(chunker, ["Yes, Rudraksh is a strong, careful problem solver, and he has done a lot."])
    assert out == ["Yes, Rudraksh is a strong,", "careful problem solver, and he has done a lot."]


def test_short_first_clause_is_not_split():
    chunker = SentenceChunker(first_chunk_min_words=4)
    assert stream(chunker, ["Yes, he is good. Bye"]) == ["Yes, he is good.", "Bye"]


def test_clause_breaks_only_apply_to_the_first_chunk_of_a_reply():
    chunker = SentenceChunker(first_chunk_min_words=2)
    out = stream(chunker, ["One two, three. Four five, six seven. "])
    assert out == ["One two,", "three.", "Four five, six seven."]
    # flush starts a new reply, so the next first chunk may split at a clause again
    assert stream(chunker, ["Alpha beta, gamma."]) == ["Alpha beta,", "gamma."]


def test_long_run_on_is_forced_out_at_max_words():
    chunker = SentenceChunker(first_chunk_min_words=99, max_words=5)
    out = chunker.push("one two three four five six seven")
    assert out == ["one two three four five"]
    assert chunker.flush() == ["six seven"]


def test_forced_split_prefers_a_clause_break():
    chunker = SentenceChunker(first_chunk_min_words=2, max_words=6)
    assert chunker.push("Hi there. ") == ["Hi there."]  # past the first chunk, so commas are not boundaries
    out = chunker.push("one two three, four five six seven")
    assert out == ["one two three,"]


def test_empty_and_whitespace_deltas_produce_nothing():
    chunker = SentenceChunker()
    assert stream(chunker, ["", "  ", "\n"]) == []


def test_forced_split_never_cuts_inside_a_number_or_time():
    # Verification finding: rfind(",") picked the comma in "1,000" and the colon in "10:30".
    chunker = SentenceChunker(first_chunk_min_words=2, max_words=6)
    assert chunker.push("Hi there. ") == ["Hi there."]
    assert chunker.push("we paid 1,000 at 10:30 sharp today") == ["we paid 1,000 at 10:30 sharp"]


def test_random_splits_never_lose_or_duplicate_text():
    import random

    rng = random.Random(7)
    words = ["Hello", "world.", "e.g.", "1,000", "10:30", "U.S.", "2024.", "No.", "**bold.**", '"hi."', "हैं।", "a,", "b;", "\n", "3.14"]
    for _ in range(2000):
        text = " ".join(rng.choice(words) for _ in range(rng.randint(1, 60)))
        cuts = sorted(rng.sample(range(len(text) + 1), k=min(len(text), rng.randint(0, 8))))
        deltas = [text[a:b] for a, b in zip([0, *cuts], [*cuts, len(text)])]
        chunker = SentenceChunker(first_chunk_min_words=rng.randint(1, 6), max_words=rng.randint(3, 25))
        out = stream(chunker, deltas)
        assert "".join(out).replace(" ", "").replace("\n", "") == text.replace(" ", "").replace("\n", "")
        assert all(chunk and chunk == chunk.strip() for chunk in out)

from src.chunking import (
    fixed_size_chunk,
    recursive_chunk,
    sentence_chunk,
    split_sentences
)

def test_fixed_size_chunk():
    chunks = fixed_size_chunk("a" * 1000, 100, 10)
    assert len(chunks) > 1
    assert all(len(chunk) <= 100 for chunk in chunks)

def test_recursive_chunk_returns_chunks():
    text = "First paragraph.\n\nSecond paragraph. " * 20
    chunks = recursive_chunk(text, 100)
    assert len(chunks) > 1

def test_sentence_chunk_keeps_short_sentences_together():
    text = "First sentence. Second sentence. Third sentence."
    chunks = sentence_chunk(text, 100)
    assert len(chunks) == 1

def test_split_sentences():
    sentences = split_sentences("Hello. How are you? Fine!")
    assert len(sentences) == 3

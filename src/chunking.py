import re

# 1. FIXED-SIZE CHUNKING
def fixed_size_chunk(text, chunk_size=300, overlap=40):
    if chunk_size <= 0 or overlap < 0 or overlap >= chunk_size:
        raise ValueError("Chunk size must be positive and overlap smaller than chunk size.")

    chunks = []
    start = 0

    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end].strip()

        if chunk:
            chunks.append(chunk)

        if end >= len(text):
            break

        start = end - overlap

    return chunks


# Helper function used by sentence and semantic chunking.
def split_sentences(text):
    sentences = re.split(r"(?<=[.!?])\s+", text.strip())
    return [sentence.strip() for sentence in sentences if sentence.strip()]


# 2. RECURSIVE CHUNKING
def recursive_chunk(text, chunk_size=300):
    if chunk_size <= 0:
        raise ValueError("Chunk size must be positive.")

    # Try splitting at larger boundaries before smaller ones.
    separators = ["\n\n", "\n", ". ", " "]
    parts = [text.strip()]

    for separator in separators:
        new_parts = []

        for part in parts:
            if len(part) > chunk_size and separator in part:
                smaller_parts = part.split(separator)
                new_parts.extend(smaller_parts)
            else:
                new_parts.append(part)

        parts = new_parts

    # If a piece is still too long, split it by character length.
    final_parts = []

    for part in parts:
        part = part.strip()

        if len(part) > chunk_size:
            for start in range(0, len(part), chunk_size):
                final_parts.append(part[start:start + chunk_size])
        elif part:
            final_parts.append(part)

    # Join small pieces until the next piece would exceed the limit.
    chunks = []
    current_chunk = ""

    for part in final_parts:
        if not current_chunk:
            current_chunk = part
        elif len(current_chunk) + len(part) + 1 <= chunk_size:
            current_chunk += " " + part
        else:
            chunks.append(current_chunk)
            current_chunk = part

    if current_chunk:
        chunks.append(current_chunk)

    return chunks


# 3. SENTENCE-BASED CHUNKING
def sentence_chunk(text, chunk_size=300):
    if chunk_size <= 0:
        raise ValueError("Chunk size must be positive.")

    sentences = split_sentences(text)
    chunks = []
    current_chunk = ""

    for sentence in sentences:
        # Handle one sentence that is longer than the chunk size.
        if len(sentence) > chunk_size:
            if current_chunk:
                chunks.append(current_chunk)
                current_chunk = ""

            for start in range(0, len(sentence), chunk_size):
                chunks.append(sentence[start:start + chunk_size])
            continue

        if not current_chunk:
            current_chunk = sentence
        elif len(current_chunk) + len(sentence) + 1 <= chunk_size:
            current_chunk += " " + sentence
        else:
            chunks.append(current_chunk)
            current_chunk = sentence

    if current_chunk:
        chunks.append(current_chunk)

    return chunks


# 4. SEMANTIC CHUNKING
def semantic_chunk(text, embedding_model, chunk_size=300, threshold=0.45):
    sentences = split_sentences(text)

    if not sentences:
        return []

    # Convert every sentence into an embedding vector.
    vectors = embedding_model.encode(
        sentences,
        normalize_embeddings=True
    )

    chunks = []
    current_chunk = sentences[0]

    for i in range(1, len(sentences)):
        # Similarity of the current sentence and previous sentence.
        similarity = float(vectors[i - 1] @ vectors[i])

        next_sentence = sentences[i]
        new_length = len(current_chunk) + len(next_sentence) + 1

        # Start a new chunk if meaning changes or size limit is reached.
        if similarity < threshold or new_length > chunk_size:
            chunks.append(current_chunk)
            current_chunk = next_sentence
        else:
            current_chunk += " " + next_sentence

    chunks.append(current_chunk)
    return chunks


# One common function to call any strategy.
def make_chunks(text, strategy, model, chunk_size, overlap, threshold):
    if strategy == "fixed":
        return fixed_size_chunk(text, chunk_size, overlap)

    if strategy == "recursive":
        return recursive_chunk(text, chunk_size)

    if strategy == "sentence":
        return sentence_chunk(text, chunk_size)

    if strategy == "semantic":
        return semantic_chunk(text, model, chunk_size, threshold)

    raise ValueError("Unknown chunking strategy: " + strategy)

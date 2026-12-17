import json
from pathlib import Path
from sentence_transformers import SentenceTransformer

from src.data_loader import load_documents, PROJECT_FOLDER
from src.chunking import make_chunks


def main():
    with open(PROJECT_FOLDER / "config.json", "r", encoding="utf-8") as file:
        config = json.load(file)

    documents = load_documents()
    model = SentenceTransformer(config["embedding_model"])

    # Print chunks from the first document so the differences are easy to see.
    document = documents[0]

    for strategy in config["strategies"]:
        print("\n" + "=" * 60)
        print("METHOD:", strategy.upper())
        print("=" * 60)

        chunks = make_chunks(
            document["text"],
            strategy,
            model,
            config["chunk_size"],
            config["overlap"],
            config["semantic_threshold"]
        )

        for number, chunk in enumerate(chunks, start=1):
            print(f"\nChunk {number}:")
            print(chunk)


if __name__ == "__main__":
    main()

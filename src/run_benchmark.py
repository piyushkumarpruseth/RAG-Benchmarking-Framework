import json
from pathlib import Path

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

from src.data_loader import load_documents, load_questions, check_dataset, PROJECT_FOLDER
from src.chunking import make_chunks
from src.metrics import precision_at_k, recall_at_k, reciprocal_rank, ndcg_at_k


def get_unique_documents(ranked_chunks):
    # Several chunks can come from the same document.
    # Keep each document only once, in retrieval order.
    document_ids = []

    for chunk in ranked_chunks:
        doc_id = chunk["doc_id"]

        if doc_id not in document_ids:
            document_ids.append(doc_id)

    return document_ids


def run_benchmark():
    config_path = PROJECT_FOLDER / "config.json"

    with open(config_path, "r", encoding="utf-8") as file:
        config = json.load(file)

    documents = load_documents()
    questions = load_questions()
    check_dataset(documents, questions)

    print("Loading embedding model...")
    model = SentenceTransformer(config["embedding_model"])

    all_results = []

    for strategy in config["strategies"]:
        print("\nRunning:", strategy)

        all_chunks = []

        # Chunk every document using the selected method.
        for document in documents:
            chunks = make_chunks(
                document["text"],
                strategy,
                model,
                config["chunk_size"],
                config["overlap"],
                config["semantic_threshold"]
            )

            for chunk_number, chunk_text in enumerate(chunks):
                all_chunks.append({
                    "text": chunk_text,
                    "doc_id": document["doc_id"],
                    "chunk_number": chunk_number
                })

        # Create embeddings for all chunks.
        chunk_texts = [chunk["text"] for chunk in all_chunks]
        chunk_vectors = model.encode(
            chunk_texts,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=True
        )

        # Test every question against the chunks.
        for question in questions:
            question_vector = model.encode(
                question["question"],
                normalize_embeddings=True,
                convert_to_numpy=True
            )

            # Normalized vectors: dot product gives cosine similarity.
            similarities = chunk_vectors @ question_vector

            # Get chunk indexes from highest similarity to lowest.
            ranked_indexes = np.argsort(-similarities)

            ranked_chunks = []
            for index in ranked_indexes:
                ranked_chunks.append(all_chunks[index])

            # Convert chunk ranking into document ranking.
            ranked_documents = get_unique_documents(ranked_chunks)
            k = config["top_k"]
            ranked_documents = ranked_documents[:k]

            relevant_documents = question["relevant_doc_ids"]

            result = {
                "strategy": strategy,
                "question_id": question["question_id"],
                "precision": precision_at_k(ranked_documents, relevant_documents, k),
                "recall": recall_at_k(ranked_documents, relevant_documents, k),
                "mrr": reciprocal_rank(ranked_documents, relevant_documents),
                "ndcg": ndcg_at_k(ranked_documents, relevant_documents, k)
            }

            all_results.append(result)

    # Save individual question scores.
    results_folder = PROJECT_FOLDER / "results"
    results_folder.mkdir(exist_ok=True)

    results_frame = pd.DataFrame(all_results)
    results_frame.to_csv(results_folder / "per_question_results.csv", index=False)

    # Calculate average score for each strategy.
    summary = results_frame.groupby("strategy")[
        ["precision", "recall", "mrr", "ndcg"]
    ].mean()

    summary.to_csv(results_folder / "summary_results.csv")

    print("\nFINAL COMPARISON")
    print(summary)
    print("\nResults saved in the results folder.")


if __name__ == "__main__":
    run_benchmark()

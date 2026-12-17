import json
from pathlib import Path

PROJECT_FOLDER = Path(__file__).resolve().parents[1]

def load_json(file_path):
    with open(file_path, "r", encoding="utf-8") as file:
        return json.load(file)


def load_documents():
    return load_json(PROJECT_FOLDER / "data" / "documents.json")


def load_questions():
    return load_json(PROJECT_FOLDER / "data" / "questions.json")


def check_dataset(documents, questions):
    document_ids = [doc["doc_id"] for doc in documents]

    if len(document_ids) != len(set(document_ids)):
        raise ValueError("Document IDs must be unique.")

    known_ids = set(document_ids)

    for question in questions:
        for relevant_id in question["relevant_doc_ids"]:
            if relevant_id not in known_ids:
                raise ValueError("Unknown relevant document: " + relevant_id)

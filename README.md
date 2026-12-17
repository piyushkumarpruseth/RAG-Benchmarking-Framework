<<<<<<< HEAD
# Research1 — Beginner-Friendly RAG Chunking Benchmark

This project compares four common chunking methods in a small retrieval pipeline:

1. Fixed-size chunking
2. Recursive chunking
3. Sentence-based chunking
4. Semantic chunking

The code is intentionally written with basic Python functions, loops, lists, and dictionaries.
It is a learning/research prototype, not a publication-ready experiment.

## Setup (Windows PowerShell)

Use Python 3.10 or 3.11.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Run the benchmark

```powershell
python -m src.run_benchmark
```

The script:
- loads the documents and questions,
- creates chunks with each strategy,
- embeds chunks and questions,
- retrieves the most similar chunks,
- converts chunk results into unique document rankings,
- calculates Precision@K, Recall@K, MRR and nDCG,
- saves results in the `results` folder.

## View chunk differences

```powershell
python -m src.show_chunks
```

This prints a small sample of the chunks made by each method.

## Run tests

```powershell
python -m pytest -q
```

## Change settings

Edit `config.json` to change:
- chunk size,
- overlap,
- retrieval K,
- embedding model.

## How the methods differ

- **Fixed-size:** takes character windows of a fixed length. It may split a sentence.
- **Recursive:** tries large text boundaries first (paragraph, sentence, then space) and falls back to smaller boundaries.
- **Sentence-based:** groups complete sentences until the size limit is reached.
- **Semantic:** compares embeddings of neighbouring sentences. It starts a new chunk when meaning similarity is below a threshold.

## Important research note

The included corpus is small and illustrative. It is only for checking that the code runs. For a research paper, replace it with a sufficiently large, legally usable and cited corpus. Create or independently review relevance labels. Keep the embedding model, chunk size policy, retrieval K and all other settings consistent across methods. Report the dataset, parameters, limitations and results transparently.

The benchmark evaluates retrieval, not the quality of generated answers. It does not establish that any method is universally better.
=======
# RAG-Benchmarking-Framework
A comparative study of fixed, recursive, sentence-based and semantic chunking strategies for RAG retrieval.
>>>>>>> 8d640a47679617556c1f5e540d5e3b6caf1349b6

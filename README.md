# SemOrigin — Semantic Plagiarism & Content Originality Detector

A local, privacy-first plagiarism detection tool that uses **sentence-transformer embeddings** and **FAISS** vector search to identify semantic similarity between documents — even when text has been paraphrased, restructured, or reworded.

Unlike keyword-matching plagiarism checkers, SemOrigin understands _meaning_. It catches paraphrased content, not just copy-paste.

## Features

- **Semantic similarity detection** — catches paraphrasing, synonym substitution, and sentence restructuring
- **FAISS-powered vector search** — fast even with thousands of reference documents
- **Three severity levels** — High (likely copied), Moderate (suspicious paraphrase), Low (topically related)
- **Originality score** — percentage-based score with visual gauge
- **Multiple output formats** — coloured terminal, JSON (for CI/CD), self-contained HTML reports
- **Flexible chunking** — sentence-level, paragraph-level, or sliding-window analysis
- **TF-IDF fallback** — works even if transformer model download fails
- **100% local** — no API keys, no cloud services, no data leaves your machine
- **CPU-only** — runs on any machine with 2–4 GB RAM

## How It Works

```
┌─────────────────┐     ┌──────────────┐     ┌──────────────────┐
│ Reference Docs   │────▶│   Chunk &    │────▶│  FAISS Index     │
│ (corpus/sources) │     │   Embed      │     │  (vector DB)     │
└─────────────────┘     └──────────────┘     └────────┬─────────┘
                                                       │
┌─────────────────┐     ┌──────────────┐              │
│ Suspect Document │────▶│   Chunk &    │──── query ──▶│
│ (to check)       │     │   Embed      │              │
└─────────────────┘     └──────────────┘     ┌────────▼─────────┐
                                              │  Match & Score   │
                                              │  per chunk       │
                                              └────────┬─────────┘
                                                       │
                                              ┌────────▼─────────┐
                                              │  Detection       │
                                              │  Report          │
                                              └──────────────────┘
```

## Setup

```bash
# Clone the repo
git clone https://github.com/bhavesh-kalluru/SemOrigin.git
cd SemOrigin

# Create virtual environment
python -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

## Quick Start

### Run the built-in demo (no files needed)

```bash
python main.py --demo
```

This loads sample reference texts about ML, NLP, and RAG, then checks a suspect essay that contains paraphrased and original content.

### Check a file against a reference corpus

```bash
python main.py --suspect data/samples/suspect_essay.txt \
               --reference-dir data/samples/ \
               --format terminal
```

### Compare two specific files

```bash
python main.py --suspect paper.txt --reference-files source1.txt source2.txt
```

### Quick inline comparison (no files)

```bash
python main.py \
  --suspect-text "Machine learning builds systems that learn from data." \
  --reference-text "ML is about building data-driven systems that learn patterns."
```

### Generate an HTML report

```bash
python main.py --suspect paper.txt --reference-dir ./corpus/ --format html --save
```

## CLI Options

| Flag | Description | Default |
|---|---|---|
| `--suspect <path>` | Path to the suspect document | — |
| `--suspect-text <str>` | Inline suspect text | — |
| `--reference-dir <path>` | Directory of reference documents | — |
| `--reference-files <paths>` | Space-separated reference file paths | — |
| `--reference-text <str>` | Inline reference text | — |
| `--format` | `terminal` / `json` / `html` | `terminal` |
| `--chunk-mode` | `sentence` / `paragraph` / `sliding` | `sentence` |
| `--threshold-high` | High-similarity threshold | `0.85` |
| `--threshold-moderate` | Moderate-similarity threshold | `0.70` |
| `--top-k` | Top-K matches per chunk | `5` |
| `--save` | Save report to `reports/` directory | off |
| `--demo` | Run built-in demo | off |
| `--verbose` | Debug-level logging | off |

## Example Output

```
  SemOrigin — Plagiarism Detection Report
  ────────────────────────────────────────────────────────────────────────
  Document   : suspect_essay.txt
  Chunks     : 8
  ────────────────────────────────────────────────────────────────────────
  Originality: 62.5%  [█████████████████████████░░░░░░░░░░░░░░░]

  🔴 High similarity   : 1
  🟡 Moderate similarity: 2
  🔵 Low similarity     : 0
  ────────────────────────────────────────────────────────────────────────

  Flagged Chunks:

  [  1] [HIGH]  score=0.9421  src=reference_ml.txt
        Suspect : Machine learning is a branch of artificial intelligence that focuses on building systems…
        Reference: Machine learning is a subset of artificial intelligence that focuses on building systems…

  [  2] [MODERATE]  score=0.7893  src=reference_nlp.txt
        Suspect : Natural language processing combines computational linguistics with machine learning…
        Reference: NLP combines computational linguistics with statistical, machine learning, and deep…
```

## Project Structure

```
SemOrigin/
├── main.py              # CLI entry point (argparse)
├── detector.py          # Plagiarism detection engine & report rendering
├── indexer.py           # FAISS index builder & query engine
├── utils.py             # Chunking, file loading, terminal colours
├── config.py            # Centralised configuration (dataclass)
├── requirements.txt     # Minimal dependencies
├── .gitignore
├── data/
│   └── samples/         # Sample reference & suspect documents
│       ├── reference_ml.txt
│       ├── reference_nlp.txt
│       └── suspect_essay.txt
└── reports/             # Generated reports (gitignored)
```

## Supported File Types

`.txt` · `.md` · `.py` · `.html` · `.csv`

## Tech Stack

| Component | Library |
|---|---|
| Embeddings | `sentence-transformers` (all-MiniLM-L6-v2) |
| Vector Search | `faiss-cpu` |
| Fallback | `scikit-learn` TF-IDF + cosine similarity |
| CLI | `argparse` (stdlib) |

## Tags

`generative-ai` `nlp` `plagiarism-detection` `semantic-search` `sentence-transformers` `faiss` `embeddings` `content-originality` `python` `cpu-only` `local-ai` `privacy-first`

## License

MIT

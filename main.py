#!/usr/bin/env python3
"""
main.py — CLI entry-point for SemOrigin: Semantic Plagiarism & Content Originality Detector.

Usage examples:
  # Compare a suspect file against a folder of reference documents
  python main.py --suspect paper.txt --reference-dir ./corpus/

  # Compare two files directly
  python main.py --suspect paper.txt --reference-files source1.txt source2.txt

  # Quick inline check (no files needed)
  python main.py --suspect-text "Your text here" --reference-text "Reference text here"

  # Change output format
  python main.py --suspect paper.txt --reference-dir ./corpus/ --format html

  # Run the built-in demo
  python main.py --demo
"""

import argparse
import logging
import os
import sys

from config import SemOriginConfig
from detector import PlagiarismDetector
from indexer import ReferenceIndex
from utils import BOLD, GREEN, RED, colour, setup_logger

logger = logging.getLogger(__name__)

# ── Model loading with fallback ──────────────────────────────────────────

def load_model(config: SemOriginConfig):
    """Load a sentence-transformers model with graceful fallback."""
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError:
        print(colour("ERROR: sentence-transformers is not installed.", RED))
        print("  → pip install sentence-transformers")
        sys.exit(1)

    for model_name in [config.model_name, config.fallback_model]:
        try:
            logger.info("Loading model: %s …", model_name)
            model = SentenceTransformer(model_name)
            logger.info("Model loaded successfully: %s", model_name)
            return model
        except Exception as exc:
            logger.warning("Failed to load %s: %s", model_name, exc)

    # Last-ditch: TF-IDF fallback
    logger.error("All transformer models failed. Falling back to TF-IDF similarity.")
    return None


# ── TF-IDF fallback detector ────────────────────────────────────────────

class TfidfFallbackDetector:
    """Minimal TF-IDF cosine similarity detector — used only when
    sentence-transformer models are unavailable."""

    def __init__(self):
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.metrics.pairwise import cosine_similarity
        self.vectorizer = TfidfVectorizer(stop_words="english", max_features=5000)
        self.cosine_similarity = cosine_similarity

    def run(self, suspect_chunks, reference_chunks, reference_sources, config):
        from detector import ChunkMatch, DetectionReport

        all_text = reference_chunks + suspect_chunks
        tfidf = self.vectorizer.fit_transform(all_text)
        ref_matrix = tfidf[: len(reference_chunks)]
        sus_matrix = tfidf[len(reference_chunks):]

        sim = self.cosine_similarity(sus_matrix, ref_matrix)

        matches = []
        high = moderate = low = 0
        for i, row in enumerate(sim):
            best_j = row.argmax()
            best_score = float(row[best_j])
            if best_score >= config.high_similarity_threshold:
                sev = "high"; high += 1
            elif best_score >= config.moderate_similarity_threshold:
                sev = "moderate"; moderate += 1
            elif best_score >= config.low_similarity_threshold:
                sev = "low"; low += 1
            else:
                continue
            matches.append(ChunkMatch(
                suspect_chunk=suspect_chunks[i],
                reference_chunk=reference_chunks[best_j],
                source=reference_sources[best_j],
                score=round(best_score, 4),
                severity=sev,
            ))

        flagged = high + moderate + low
        originality = round((1 - flagged / max(len(suspect_chunks), 1)) * 100, 1)
        return DetectionReport(
            suspect_file="inline-text",
            total_chunks=len(suspect_chunks),
            flagged_chunks=flagged,
            originality_pct=originality,
            high_matches=high, moderate_matches=moderate, low_matches=low,
            matches=matches,
        )


# ── Demo data ────────────────────────────────────────────────────────────

DEMO_REFERENCE = {
    "wiki-ml.txt": (
        "Machine learning is a subset of artificial intelligence that focuses on "
        "building systems that learn from data. Unlike traditional programming where "
        "rules are explicitly coded, machine learning algorithms identify patterns in "
        "data and make decisions with minimal human intervention. Supervised learning "
        "uses labelled datasets to train models that can predict outcomes. "
        "Unsupervised learning finds hidden patterns in data without labelled responses. "
        "Reinforcement learning trains agents to make sequences of decisions by "
        "rewarding desired behaviours and penalising undesired ones. Deep learning, "
        "a subset of machine learning, uses neural networks with many layers to model "
        "complex patterns in large amounts of data."
    ),
    "wiki-nlp.txt": (
        "Natural language processing is a field of computer science and artificial "
        "intelligence concerned with the interactions between computers and human "
        "language. NLP combines computational linguistics with statistical, machine "
        "learning, and deep learning models. Key NLP tasks include sentiment analysis, "
        "named entity recognition, machine translation, text summarisation, and "
        "question answering. Transformer architectures, introduced in the paper "
        "Attention Is All You Need, have revolutionised NLP by enabling models to "
        "process entire sequences in parallel rather than sequentially."
    ),
    "blog-rag.txt": (
        "Retrieval-Augmented Generation, or RAG, is a technique that enhances large "
        "language models by combining them with external knowledge retrieval. In a "
        "RAG pipeline, a user query is first converted into a vector embedding. This "
        "embedding is used to search a vector database for relevant documents. The "
        "retrieved documents are then passed alongside the original query to the "
        "language model, which generates a grounded response. RAG reduces hallucination "
        "and keeps answers factually accurate without retraining the model."
    ),
}

DEMO_SUSPECT = (
    "Machine learning is a branch of artificial intelligence that focuses on "
    "building systems that learn from data. Rather than explicitly programming rules, "
    "ML algorithms identify patterns and make decisions with minimal human input. "
    "Natural language processing combines computational linguistics with machine "
    "learning and deep learning models to enable computers to understand human language. "
    "RAG is a technique that enhances language models by combining them with external "
    "knowledge retrieval using vector databases. "
    "Quantum computing, on the other hand, is an entirely different field that leverages "
    "quantum mechanical phenomena such as superposition and entanglement to perform "
    "computations that are infeasible for classical computers."
)


# ── CLI ──────────────────────────────────────────────────────────────────

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="semorigin",
        description="SemOrigin — Semantic Plagiarism & Content Originality Detector",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="Examples:\n"
               "  python main.py --demo\n"
               "  python main.py --suspect paper.txt --reference-dir ./corpus/\n"
               "  python main.py --suspect paper.txt --reference-files a.txt b.txt\n",
    )

    # Suspect input
    sus = p.add_mutually_exclusive_group()
    sus.add_argument("--suspect", type=str, help="Path to the suspect document")
    sus.add_argument("--suspect-text", type=str, help="Inline suspect text (quoted string)")

    # Reference input
    ref = p.add_mutually_exclusive_group()
    ref.add_argument("--reference-dir", type=str, help="Directory of reference documents")
    ref.add_argument("--reference-files", nargs="+", help="Individual reference file paths")
    ref.add_argument("--reference-text", type=str, help="Inline reference text (for quick comparison)")

    # Options
    p.add_argument("--format", choices=["terminal", "json", "html"], default="terminal",
                   help="Report output format (default: terminal)")
    p.add_argument("--chunk-mode", choices=["sentence", "paragraph", "sliding"], default="sentence",
                   help="How to chunk documents (default: sentence)")
    p.add_argument("--threshold-high", type=float, default=0.85,
                   help="High-similarity threshold (default: 0.85)")
    p.add_argument("--threshold-moderate", type=float, default=0.70,
                   help="Moderate-similarity threshold (default: 0.70)")
    p.add_argument("--top-k", type=int, default=5,
                   help="Top-K matches per chunk (default: 5)")
    p.add_argument("--save", action="store_true",
                   help="Save report to reports/ directory")
    p.add_argument("--demo", action="store_true",
                   help="Run a built-in demo with sample data")
    p.add_argument("--verbose", action="store_true", help="Enable debug logging")

    return p


def main():
    parser = build_parser()
    args = parser.parse_args()

    # Config
    config = SemOriginConfig(
        report_format=args.format,
        chunk_mode=args.chunk_mode,
        high_similarity_threshold=args.threshold_high,
        moderate_similarity_threshold=args.threshold_moderate,
        top_k=args.top_k,
        log_level="DEBUG" if args.verbose else "INFO",
    )
    setup_logger(config)

    # ── Demo mode ────────────────────────────────────────────────────────
    if args.demo:
        print(colour("\n  ▶ Running SemOrigin demo …\n", BOLD))
        model = load_model(config)

        if model is None:
            # TF-IDF fallback
            from utils import chunk_text
            fb = TfidfFallbackDetector()
            ref_chunks, ref_sources = [], []
            for label, text in DEMO_REFERENCE.items():
                cs = chunk_text(text, config)
                ref_chunks.extend(cs)
                ref_sources.extend([label] * len(cs))
            sus_chunks = chunk_text(DEMO_SUSPECT, config)
            report = fb.run(sus_chunks, ref_chunks, ref_sources, config)
            det = PlagiarismDetector(config, None)
        else:
            ref_index = ReferenceIndex(config, model)
            ref_index.build_from_texts(DEMO_REFERENCE)
            det = PlagiarismDetector(config, ref_index)
            report = det.analyse(suspect_text=DEMO_SUSPECT, suspect_label="demo-suspect.txt")

        print(det.render_terminal(report))
        if args.save:
            path = det.save_report(report)
            print(f"  Report saved → {path}\n")
        return

    # ── Validate inputs ──────────────────────────────────────────────────
    if not args.suspect and not args.suspect_text:
        parser.error("Provide --suspect <file>, --suspect-text <text>, or --demo")

    if not args.reference_dir and not args.reference_files and not args.reference_text:
        parser.error("Provide --reference-dir, --reference-files, or --reference-text")

    # ── Load model ───────────────────────────────────────────────────────
    model = load_model(config)

    if model is None and not args.reference_text:
        print(colour("ERROR: No model available and TF-IDF fallback requires --reference-text mode.", RED))
        sys.exit(1)

    # ── Handle TF-IDF fallback for inline mode ───────────────────────────
    if model is None:
        from utils import chunk_text
        fb = TfidfFallbackDetector()
        ref_chunks = chunk_text(args.reference_text, config)
        ref_sources = ["reference"] * len(ref_chunks)
        sus_text = args.suspect_text if args.suspect_text else load_document(args.suspect, config)
        sus_chunks = chunk_text(sus_text, config)
        report = fb.run(sus_chunks, ref_chunks, ref_sources, config)
        det = PlagiarismDetector(config, None)
        print(det.render_terminal(report))
        if args.save:
            det.save_report(report)
        return

    # ── Build reference index ────────────────────────────────────────────
    ref_index = ReferenceIndex(config, model)

    if args.reference_text:
        ref_index.build_from_texts({"reference": args.reference_text})
    elif args.reference_dir:
        # Exclude the suspect file itself from the reference corpus
        suspect_abs = os.path.abspath(args.suspect) if args.suspect else None
        files = [
            os.path.join(args.reference_dir, f)
            for f in os.listdir(args.reference_dir)
            if os.path.splitext(f)[1].lower() in config.supported_extensions
            and (suspect_abs is None or os.path.abspath(os.path.join(args.reference_dir, f)) != suspect_abs)
        ]
        if not files:
            print(colour(f"ERROR: No supported files found in {args.reference_dir}", RED))
            sys.exit(1)
        ref_index.build_from_files(files)
    elif args.reference_files:
        ref_index.build_from_files(args.reference_files)

    if ref_index.index is None or ref_index.index.ntotal == 0:
        print(colour("ERROR: Reference index is empty — nothing to compare against.", RED))
        sys.exit(1)

    # ── Run detection ────────────────────────────────────────────────────
    det = PlagiarismDetector(config, ref_index)

    if args.suspect_text:
        report = det.analyse(suspect_text=args.suspect_text)
    else:
        report = det.analyse(suspect_path=args.suspect)

    # ── Output ───────────────────────────────────────────────────────────
    if config.report_format == "terminal":
        print(det.render_terminal(report))
    elif config.report_format == "json":
        print(det.render_json(report))
    elif config.report_format == "html":
        html = det.render_html(report)
        print(html)

    if args.save:
        path = det.save_report(report)
        print(f"\n  Report saved → {path}")


if __name__ == "__main__":
    main()

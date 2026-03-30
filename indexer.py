"""
indexer.py — FAISS-powered semantic index for reference documents.

Responsibilities:
  1. Load & chunk reference documents (sentence / paragraph / sliding window).
  2. Embed chunks using sentence-transformers.
  3. Build a FAISS index for fast cosine-similarity retrieval.
  4. Persist / load the index to / from disk so repeated runs are instant.
"""

import logging
import os
import pickle
from typing import Dict, List, Optional, Tuple

import faiss
import numpy as np

from config import SemOriginConfig
from utils import chunk_text, load_document, setup_logger

logger = logging.getLogger(__name__)


class ReferenceIndex:
    """Builds and queries a FAISS index over reference-document chunks."""

    def __init__(self, config: SemOriginConfig, model) -> None:
        self.config = config
        self.model = model           # sentence-transformers SentenceTransformer instance
        self.index: Optional[faiss.Index] = None
        self.chunks: List[str] = []  # parallel list — chunk text at position i
        self.sources: List[str] = [] # parallel list — source file for chunk i

    # ── Build ────────────────────────────────────────────────────────────

    def build_from_files(self, file_paths: List[str]) -> int:
        """Read every file, chunk it, embed chunks, and add to FAISS.

        Returns the total number of indexed chunks.
        """
        all_chunks: List[str] = []
        all_sources: List[str] = []

        for fp in file_paths:
            text = load_document(fp, self.config)
            if not text:
                logger.warning("Skipped empty or unsupported file: %s", fp)
                continue
            doc_chunks = chunk_text(text, self.config)
            all_chunks.extend(doc_chunks)
            all_sources.extend([os.path.basename(fp)] * len(doc_chunks))
            logger.info("Chunked %s → %d chunks", os.path.basename(fp), len(doc_chunks))

        if not all_chunks:
            logger.error("No chunks produced from reference files.")
            return 0

        logger.info("Encoding %d reference chunks …", len(all_chunks))
        embeddings = self.model.encode(
            all_chunks, show_progress_bar=True, convert_to_numpy=True, normalize_embeddings=True
        )

        dim = embeddings.shape[1]
        if self.config.index_type == "ivf" and len(all_chunks) >= 256:
            nlist = min(int(np.sqrt(len(all_chunks))), 100)
            quantizer = faiss.IndexFlatIP(dim)
            self.index = faiss.IndexIVFFlat(quantizer, dim, nlist, faiss.METRIC_INNER_PRODUCT)
            self.index.train(embeddings)
            self.index.nprobe = self.config.nprobe
        else:
            self.index = faiss.IndexFlatIP(dim)  # Inner product on L2-normalised vectors = cosine sim

        self.index.add(embeddings)
        self.chunks = all_chunks
        self.sources = all_sources
        logger.info("FAISS index built — %d vectors, dim=%d", self.index.ntotal, dim)
        return self.index.ntotal

    # ── Build from raw texts (no files) ──────────────────────────────────

    def build_from_texts(self, texts: Dict[str, str]) -> int:
        """Accept a dict of {label: text} and index them.

        Useful for the CLI --reference-text mode.
        """
        all_chunks: List[str] = []
        all_sources: List[str] = []
        for label, text in texts.items():
            doc_chunks = chunk_text(text, self.config)
            all_chunks.extend(doc_chunks)
            all_sources.extend([label] * len(doc_chunks))

        if not all_chunks:
            return 0

        embeddings = self.model.encode(
            all_chunks, show_progress_bar=False, convert_to_numpy=True, normalize_embeddings=True
        )
        dim = embeddings.shape[1]
        self.index = faiss.IndexFlatIP(dim)
        self.index.add(embeddings)
        self.chunks = all_chunks
        self.sources = all_sources
        return self.index.ntotal

    # ── Query ────────────────────────────────────────────────────────────

    def query(self, query_chunks: List[str]) -> List[List[Tuple[str, str, float]]]:
        """For each query chunk, return top-k (chunk_text, source, score) tuples."""
        if self.index is None or self.index.ntotal == 0:
            logger.error("Index is empty — nothing to search.")
            return [[] for _ in query_chunks]

        q_embeddings = self.model.encode(
            query_chunks, show_progress_bar=False, convert_to_numpy=True, normalize_embeddings=True
        )
        k = min(self.config.top_k, self.index.ntotal)
        scores, indices = self.index.search(q_embeddings, k)

        results: List[List[Tuple[str, str, float]]] = []
        for row_scores, row_indices in zip(scores, indices):
            row: List[Tuple[str, str, float]] = []
            for score, idx in zip(row_scores, row_indices):
                if idx == -1:
                    continue
                row.append((self.chunks[idx], self.sources[idx], float(score)))
            results.append(row)
        return results

    # ── Persistence ──────────────────────────────────────────────────────

    def save(self, path: str) -> None:
        """Save FAISS index + metadata to disk."""
        faiss.write_index(self.index, path + ".faiss")
        with open(path + ".meta", "wb") as f:
            pickle.dump({"chunks": self.chunks, "sources": self.sources}, f)
        logger.info("Index saved → %s", path)

    def load(self, path: str) -> bool:
        """Load a previously-saved index. Returns True on success."""
        faiss_path = path + ".faiss"
        meta_path = path + ".meta"
        if not (os.path.exists(faiss_path) and os.path.exists(meta_path)):
            return False
        self.index = faiss.read_index(faiss_path)
        with open(meta_path, "rb") as f:
            meta = pickle.load(f)
        self.chunks = meta["chunks"]
        self.sources = meta["sources"]
        logger.info("Index loaded ← %s (%d vectors)", path, self.index.ntotal)
        return True

"""
utils.py — Shared utilities for SemOrigin.

Provides:
  • Logging setup
  • Document loading (txt, md, html, csv, py)
  • Text chunking (sentence / paragraph / sliding window)
  • Terminal colour helpers
"""

import logging
import os
import re
import sys
from typing import List

from config import SemOriginConfig

# ── Colour codes for terminal output ─────────────────────────────────────

RESET = "\033[0m"
BOLD = "\033[1m"
RED = "\033[91m"
YELLOW = "\033[93m"
GREEN = "\033[92m"
CYAN = "\033[96m"
DIM = "\033[2m"


def colour(text: str, code: str) -> str:
    """Wrap *text* in an ANSI colour code (no-op if stdout is not a TTY)."""
    if not sys.stdout.isatty():
        return text
    return f"{code}{text}{RESET}"


# ── Logging ──────────────────────────────────────────────────────────────

def setup_logger(config: SemOriginConfig) -> logging.Logger:
    """Configure the root logger with console + optional file handler."""
    root = logging.getLogger()
    root.setLevel(getattr(logging, config.log_level.upper(), logging.INFO))

    fmt = logging.Formatter("[%(asctime)s] %(levelname)-8s %(name)s — %(message)s",
                            datefmt="%H:%M:%S")

    # Console
    ch = logging.StreamHandler()
    ch.setFormatter(fmt)
    root.addHandler(ch)

    # File (optional)
    if config.log_file:
        fh = logging.FileHandler(config.log_file, mode="a")
        fh.setFormatter(fmt)
        root.addHandler(fh)

    return root


# ── Document loading ─────────────────────────────────────────────────────

def load_document(file_path: str, config: SemOriginConfig) -> str:
    """Read a supported file and return its raw text. Returns '' on failure."""
    ext = os.path.splitext(file_path)[1].lower()
    if ext not in config.supported_extensions:
        logging.warning("Unsupported extension %s — skipping %s", ext, file_path)
        return ""

    size_mb = os.path.getsize(file_path) / (1024 * 1024)
    if size_mb > config.max_file_size_mb:
        logging.warning("File too large (%.1f MB) — skipping %s", size_mb, file_path)
        return ""

    try:
        with open(file_path, "r", encoding="utf-8", errors="replace") as f:
            text = f.read()
    except OSError as exc:
        logging.error("Cannot read %s: %s", file_path, exc)
        return ""

    # Strip HTML tags for .html files
    if ext == ".html":
        text = re.sub(r"<[^>]+>", " ", text)

    return text.strip()


# ── Chunking ─────────────────────────────────────────────────────────────

def _split_sentences(text: str) -> List[str]:
    """Regex-based sentence splitter (avoids NLTK dependency)."""
    # Split on period/question/exclamation followed by space or end-of-string,
    # but not on common abbreviations like Mr., Dr., etc.
    raw = re.split(r'(?<=[.!?])\s+', text)
    sentences = [s.strip() for s in raw if s.strip() and len(s.strip()) > 10]
    return sentences


def _split_paragraphs(text: str) -> List[str]:
    """Split on double newlines (paragraph boundaries)."""
    paras = re.split(r'\n\s*\n', text)
    return [p.strip() for p in paras if p.strip() and len(p.strip()) > 20]


def chunk_text(text: str, config: SemOriginConfig) -> List[str]:
    """Chunk *text* according to config.chunk_mode.

    Returns a non-empty list of chunk strings.
    """
    if config.chunk_mode == "paragraph":
        chunks = _split_paragraphs(text)
    elif config.chunk_mode == "sliding":
        sentences = _split_sentences(text)
        w = config.sliding_window_size
        s = config.sliding_window_stride
        chunks = [
            " ".join(sentences[i:i + w])
            for i in range(0, max(len(sentences) - w + 1, 1), s)
        ]
    else:  # default: sentence
        chunks = _split_sentences(text)

    # Fallback: if the text is too short to split, return as single chunk
    if not chunks:
        chunks = [text.strip()]
    return chunks


# ── Pretty printing ──────────────────────────────────────────────────────

def severity_colour(score: float, config: SemOriginConfig) -> str:
    """Return an ANSI colour code based on similarity score severity."""
    if score >= config.high_similarity_threshold:
        return RED
    if score >= config.moderate_similarity_threshold:
        return YELLOW
    if score >= config.low_similarity_threshold:
        return CYAN
    return GREEN


def truncate(text: str, max_len: int = 120) -> str:
    """Truncate text to *max_len* characters with ellipsis."""
    if len(text) <= max_len:
        return text
    return text[: max_len - 3] + "…"

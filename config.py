"""
config.py — Centralized configuration for SemOrigin.

All tunable parameters live here so nothing is hardcoded elsewhere.
"""

import os
from dataclasses import dataclass, field
from typing import List


@dataclass
class SemOriginConfig:
    """Holds every tunable knob for the plagiarism detector."""

    # ── Model ────────────────────────────────────────────────────────────
    model_name: str = "all-MiniLM-L6-v2"          # 384-dim, ~80 MB, CPU-friendly
    fallback_model: str = "paraphrase-MiniLM-L3-v2"  # Even smaller fallback

    # ── Similarity thresholds ────────────────────────────────────────────
    high_similarity_threshold: float = 0.85        # Likely plagiarised
    moderate_similarity_threshold: float = 0.70    # Suspicious / paraphrased
    low_similarity_threshold: float = 0.50         # Possibly related

    # ── Chunking ─────────────────────────────────────────────────────────
    chunk_mode: str = "sentence"                   # "sentence" | "paragraph" | "sliding"
    sliding_window_size: int = 3                   # sentences per window (sliding mode)
    sliding_window_stride: int = 1                 # step between windows

    # ── FAISS index ──────────────────────────────────────────────────────
    index_type: str = "flat"                       # "flat" (exact) | "ivf" (approximate)
    nprobe: int = 10                               # IVF search depth (ignored for flat)
    top_k: int = 5                                 # matches to return per query chunk

    # ── Report ───────────────────────────────────────────────────────────
    report_format: str = "terminal"                # "terminal" | "json" | "html"
    report_dir: str = os.path.join(os.path.dirname(__file__), "reports")

    # ── Logging ──────────────────────────────────────────────────────────
    log_level: str = "INFO"
    log_file: str = os.path.join(os.path.dirname(__file__), "semorigin.log")

    # ── File handling ────────────────────────────────────────────────────
    supported_extensions: List[str] = field(
        default_factory=lambda: [".txt", ".md", ".py", ".html", ".csv"]
    )
    max_file_size_mb: float = 10.0

    def __post_init__(self):
        os.makedirs(self.report_dir, exist_ok=True)

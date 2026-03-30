"""
detector.py — Core plagiarism detection engine.

Pipeline:
  1. Chunk the suspect document.
  2. Query the FAISS reference index for each chunk.
  3. Classify matches into High / Moderate / Low similarity.
  4. Compute an overall originality score.
  5. Generate a structured report (terminal / JSON / HTML).
"""

import json
import logging
import os
from dataclasses import asdict, dataclass, field
from datetime import datetime
from typing import Dict, List, Optional

from config import SemOriginConfig
from indexer import ReferenceIndex
from utils import (
    BOLD,
    DIM,
    GREEN,
    RED,
    RESET,
    chunk_text,
    colour,
    load_document,
    severity_colour,
    truncate,
)

logger = logging.getLogger(__name__)


# ── Data classes for results ─────────────────────────────────────────────

@dataclass
class ChunkMatch:
    """A single match between a suspect chunk and a reference chunk."""
    suspect_chunk: str
    reference_chunk: str
    source: str
    score: float
    severity: str  # "high" | "moderate" | "low" | "original"


@dataclass
class DetectionReport:
    """Full plagiarism-detection report for a suspect document."""
    suspect_file: str
    total_chunks: int
    flagged_chunks: int
    originality_pct: float
    high_matches: int
    moderate_matches: int
    low_matches: int
    matches: List[ChunkMatch] = field(default_factory=list)
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat(timespec="seconds"))


# ── Detector ─────────────────────────────────────────────────────────────

class PlagiarismDetector:
    """Runs the full detection pipeline and produces reports."""

    def __init__(self, config: SemOriginConfig, ref_index: ReferenceIndex) -> None:
        self.config = config
        self.ref_index = ref_index

    def analyse(self, suspect_path: Optional[str] = None,
                suspect_text: Optional[str] = None,
                suspect_label: str = "inline-text") -> DetectionReport:
        """Analyse a suspect document against the reference index.

        Provide either *suspect_path* (file on disk) or *suspect_text*.
        """
        if suspect_path:
            text = load_document(suspect_path, self.config)
            label = os.path.basename(suspect_path)
        elif suspect_text:
            text = suspect_text.strip()
            label = suspect_label
        else:
            raise ValueError("Provide suspect_path or suspect_text")

        if not text:
            logger.error("Suspect document is empty.")
            return DetectionReport(suspect_file=label, total_chunks=0,
                                   flagged_chunks=0, originality_pct=100.0,
                                   high_matches=0, moderate_matches=0, low_matches=0)

        chunks = chunk_text(text, self.config)
        logger.info("Suspect document → %d chunks", len(chunks))

        raw_results = self.ref_index.query(chunks)

        # Classify each chunk's best match
        matches: List[ChunkMatch] = []
        high = moderate = low = 0

        for q_chunk, hits in zip(chunks, raw_results):
            if not hits:
                continue
            best_text, best_src, best_score = hits[0]

            if best_score >= self.config.high_similarity_threshold:
                severity = "high"
                high += 1
            elif best_score >= self.config.moderate_similarity_threshold:
                severity = "moderate"
                moderate += 1
            elif best_score >= self.config.low_similarity_threshold:
                severity = "low"
                low += 1
            else:
                severity = "original"
                continue  # skip genuinely original chunks from the report

            matches.append(ChunkMatch(
                suspect_chunk=q_chunk,
                reference_chunk=best_text,
                source=best_src,
                score=round(best_score, 4),
                severity=severity,
            ))

        flagged = high + moderate + low
        originality = round((1 - flagged / max(len(chunks), 1)) * 100, 1)

        report = DetectionReport(
            suspect_file=label,
            total_chunks=len(chunks),
            flagged_chunks=flagged,
            originality_pct=originality,
            high_matches=high,
            moderate_matches=moderate,
            low_matches=low,
            matches=matches,
        )
        logger.info("Analysis complete — originality %.1f%%", originality)
        return report

    # ── Report rendering ─────────────────────────────────────────────────

    def render_terminal(self, report: DetectionReport) -> str:
        """Pretty-print the report for the terminal."""
        lines: List[str] = []
        sep = "─" * 72

        lines.append("")
        lines.append(colour(f"  {'SemOrigin — Plagiarism Detection Report':^68}", BOLD))
        lines.append(colour(f"  {sep}", DIM))
        lines.append(f"  Document   : {report.suspect_file}")
        lines.append(f"  Chunks     : {report.total_chunks}")
        lines.append(f"  Timestamp  : {report.timestamp}")
        lines.append(colour(f"  {sep}", DIM))

        # Originality gauge
        orig = report.originality_pct
        bar_len = 40
        filled = int(bar_len * orig / 100)
        bar = "█" * filled + "░" * (bar_len - filled)
        orig_colour = GREEN if orig >= 80 else RED if orig < 50 else "\033[93m"
        lines.append(f"  Originality: {colour(f'{orig}%', orig_colour)}  [{bar}]")

        lines.append("")
        lines.append(f"  🔴 High similarity   : {report.high_matches}")
        lines.append(f"  🟡 Moderate similarity: {report.moderate_matches}")
        lines.append(f"  🔵 Low similarity     : {report.low_matches}")
        lines.append(colour(f"  {sep}", DIM))

        if not report.matches:
            lines.append(colour("  ✅ No significant matches found — content appears original.", GREEN))
        else:
            lines.append("")
            lines.append(colour("  Flagged Chunks:", BOLD))
            lines.append("")
            for i, m in enumerate(report.matches, 1):
                sev_col = severity_colour(m.score, self.config)
                tag = m.severity.upper()
                lines.append(f"  [{i:>3}] {colour(f'[{tag}]', sev_col)}  score={m.score:.4f}  src={m.source}")
                lines.append(f"        Suspect : {truncate(m.suspect_chunk, 100)}")
                lines.append(f"        Reference: {truncate(m.reference_chunk, 100)}")
                lines.append("")

        lines.append(colour(f"  {sep}", DIM))
        lines.append("")
        return "\n".join(lines)

    def render_json(self, report: DetectionReport) -> str:
        """Serialise the report as indented JSON."""
        data = asdict(report)
        return json.dumps(data, indent=2, ensure_ascii=False)

    def render_html(self, report: DetectionReport) -> str:
        """Generate a self-contained HTML report."""
        rows = ""
        for m in report.matches:
            bg = {"high": "#ffcccc", "moderate": "#fff3cd", "low": "#cce5ff"}.get(m.severity, "#fff")
            rows += f"""
            <tr style="background:{bg}">
              <td>{m.severity.upper()}</td>
              <td>{m.score:.4f}</td>
              <td>{m.source}</td>
              <td>{truncate(m.suspect_chunk, 200)}</td>
              <td>{truncate(m.reference_chunk, 200)}</td>
            </tr>"""

        orig = report.originality_pct
        bar_colour = "#28a745" if orig >= 80 else "#dc3545" if orig < 50 else "#ffc107"

        html = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<title>SemOrigin Report — {report.suspect_file}</title>
<style>
  body {{ font-family: 'Segoe UI', sans-serif; max-width: 960px; margin: 2rem auto; padding: 0 1rem; }}
  h1 {{ color: #1a1a2e; }}
  .bar {{ background: #eee; border-radius: 8px; overflow: hidden; height: 28px; margin: 0.5rem 0; }}
  .fill {{ height: 100%; background: {bar_colour}; text-align: center; color: #fff; line-height: 28px; font-weight: bold; }}
  table {{ width: 100%; border-collapse: collapse; margin-top: 1.5rem; }}
  th, td {{ border: 1px solid #ddd; padding: 8px; font-size: 0.9rem; }}
  th {{ background: #1a1a2e; color: #fff; }}
  .meta {{ color: #555; font-size: 0.9rem; }}
</style></head><body>
<h1>SemOrigin — Plagiarism Report</h1>
<p class="meta">Document: <strong>{report.suspect_file}</strong> &bull;
   Chunks: {report.total_chunks} &bull; Generated: {report.timestamp}</p>
<h3>Originality: {orig}%</h3>
<div class="bar"><div class="fill" style="width:{orig}%">{orig}%</div></div>
<p>🔴 High: {report.high_matches} &nbsp; 🟡 Moderate: {report.moderate_matches} &nbsp; 🔵 Low: {report.low_matches}</p>
<table><thead><tr><th>Severity</th><th>Score</th><th>Source</th><th>Suspect Chunk</th><th>Reference Chunk</th></tr></thead>
<tbody>{rows if rows else '<tr><td colspan="5" style="text-align:center;color:green">✅ No significant matches — content appears original.</td></tr>'}
</tbody></table>
</body></html>"""
        return html

    def save_report(self, report: DetectionReport) -> str:
        """Render and save the report according to config.report_format.

        Returns the saved file path.
        """
        fmt = self.config.report_format
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        base = os.path.splitext(report.suspect_file)[0]

        if fmt == "json":
            content = self.render_json(report)
            ext = ".json"
        elif fmt == "html":
            content = self.render_html(report)
            ext = ".html"
        else:
            content = self.render_terminal(report)
            ext = ".txt"

        filename = f"report_{base}_{ts}{ext}"
        path = os.path.join(self.config.report_dir, filename)
        with open(path, "w", encoding="utf-8") as f:
            f.write(content)
        logger.info("Report saved → %s", path)
        return path

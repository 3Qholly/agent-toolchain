"""
PDF text extraction utility for DeerFlow skills.
Uses PyPDF2 for PDF parsing with fallback to raw text.
"""

from pathlib import Path
from typing import Optional
import re
import logging

logger = logging.getLogger(__name__)


def extract_pdf_text(pdf_path: str, max_pages: Optional[int] = None) -> str:
    """Extract readable text from a PDF file.

    Args:
        pdf_path: Path to the PDF file.
        max_pages: Maximum number of pages to extract (None = all).

    Returns:
        Extracted text string with page markers.
    """
    path = Path(pdf_path)
    if not path.exists():
        raise FileNotFoundError(f"PDF file not found: {pdf_path}")

    if path.suffix.lower() != ".pdf":
        return path.read_text(encoding="utf-8", errors="replace")

    return _extract_with_pypdf2(path, max_pages)


def _extract_with_pypdf2(path: Path, max_pages: Optional[int]) -> str:
    """Extract text using PyPDF2."""
    import sys
    import os
    vendor_path = os.path.join(os.path.dirname(__file__), "_vendor")
    if vendor_path not in sys.path:
        sys.path.insert(0, vendor_path)

    from PyPDF2 import PdfReader

    reader = PdfReader(str(path))
    total_pages = len(reader.pages)
    pages_to_read = min(total_pages, max_pages) if max_pages else total_pages

    parts = [f"[PDF: {path.name} | {total_pages} pages]"]

    for i in range(pages_to_read):
        page = reader.pages[i]
        text = page.extract_text()
        if text and text.strip():
            parts.append(f"\n--- Page {i + 1} ---\n")
            parts.append(_clean_text(text))

    if pages_to_read < total_pages:
        parts.append(f"\n[... truncated at page {pages_to_read} of {total_pages}]")

    return "".join(parts)


def _clean_text(text: str) -> str:
    """Clean extracted text: normalize whitespace, fix common encoding artifacts."""
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = text.replace(" ", " ")
    return text.strip()


def extract_abstract(text: str) -> str:
    """Heuristically extract the abstract section from paper text."""
    patterns = [
        r"(?i)abstract\s*[─\-–—]*\s*\n(.+?)(?=\n\s*(?:introduction|keywords|index terms|i\.?\s+introduction))",
        r"(?i)abstract\s*[─\-–—]*\s*(.+?)(?=\n\s*\n\s*[IVX]+\.)",
        r"(?i)abstract[：:]\s*(.+?)(?=\n\s*\n)",
    ]
    for p in patterns:
        m = re.search(p, text, re.DOTALL)
        if m:
            return m.group(1).strip()[:2000]
    return ""


def extract_keywords(text: str) -> list[str]:
    """Extract keywords/index terms from paper text."""
    patterns = [
        r"(?i)(?:keywords|index terms|key words)\s*[─\-–—:：]*\s*\n?(.+?)(?=\n\s*\n)",
        r"(?i)keywords[：:]\s*(.+?)(?=\n)",
    ]
    for p in patterns:
        m = re.search(p, text)
        if m:
            kw_text = m.group(1).strip()
            kws = re.split(r"[,;，；·•·\t]+", kw_text)
            return [k.strip().lower() for k in kws if k.strip()]
    return []


def detect_sections(text: str) -> dict[str, str]:
    """Detect major sections in a paper."""
    sections = {}
    section_patterns = {
        "abstract": r"(?i)\babstract\b",
        "introduction": r"(?i)\bintroducti(?:on|ng)\b",
        "related_work": r"(?i)\brelated\s+work\b",
        "system_model": r"(?i)\b(?:system|network|signal)\s*model\b",
        "proposed": r"(?i)\bproposed\b",
        "algorithm": r"(?i)\b(?:proposed\s+)?algorithm\b",
        "experiment": r"(?i)\b(?:experiment|simulation|evaluation|result)\b",
        "conclusion": r"(?i)\bconclusion\b",
    }

    lines = text.split("\n")
    for key, pattern in section_patterns.items():
        matches = [(i, line) for i, line in enumerate(lines) if re.search(pattern, line)]
        if matches:
            sections[key] = {"start_line": matches[0][0], "title": matches[0][1].strip()}

    return sections


def count_math_expressions(text: str) -> int:
    """Count approximate number of mathematical expressions."""
    math_patterns = [
        r"\$[^\$]+\$",
        r"\\begin\{equation",
        r"\\begin\{align",
        r"\\sum",
        r"\\int",
        r"\\frac",
        r"\\mathbb",
        r"\\mathbf",
        r"\\mathcal",
        r"\\partial",
    ]
    count = sum(len(re.findall(p, text)) for p in math_patterns)
    return count


def detect_algorithm_mentions(text: str) -> list[dict]:
    """Detect algorithm mentions and descriptions in paper text."""
    algo_keywords = [
        "WLS", "SDP", "MLE", "LMS", "RLS", "Kalman", "particle filter",
        "gradient descent", "Newton", "Gauss-Newton", "Levenberg-Marquardt",
        "convex optimization", "semidefinite", "iterative", "closed-form",
        "expectation-maximization", "EM algorithm", "belief propagation",
        "compressed sensing", "sparse recovery", "LASSO",
        "deep learning", "neural network", "CNN", "RNN", "LSTM",
        "reinforcement learning", "Q-learning",
    ]
    found = []
    for kw in algo_keywords:
        if kw.lower() in text.lower():
            count = text.lower().count(kw.lower())
            found.append({"keyword": kw, "mentions": count})
    found.sort(key=lambda x: x["mentions"], reverse=True)
    return found


def extract_references_section(text: str) -> str:
    """Extract the references/bibliography section."""
    patterns = [
        r"(?i)\nreferences\s*\n(.+?)$",
        r"(?i)\nbibliography\s*\n(.+?)$",
        r"(?i)\nREFERENCES\s*\n(.+?)$",
    ]
    for p in patterns:
        m = re.search(p, text, re.DOTALL)
        if m:
            return m.group(1).strip()[:5000]
    return ""
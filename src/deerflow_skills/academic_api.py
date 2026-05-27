"""
Academic API connectors for DeerFlow skills.
Provides interfaces to arXiv, Semantic Scholar, etc.
"""

from __future__ import annotations

import json
import logging
import re
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from typing import Any, Optional

logger = logging.getLogger(__name__)


@dataclass
class PaperInfo:
    """Information about a research paper."""
    title: str = ""
    authors: list[str] = field(default_factory=list)
    year: int = 0
    venue: str = ""
    citations: int = 0
    arxiv_id: str = ""
    doi: str = ""
    abstract: str = ""
    url: str = ""
    keywords: list[str] = field(default_factory=list)


class ArxivAPI:
    """arXiv API client (free, no API key required)."""

    BASE_URL = "http://export.arxiv.org/api/query"

    def search(
        self,
        query: str,
        max_results: int = 10,
        start: int = 0,
        sort_by: str = "relevance",
    ) -> list[PaperInfo]:
        """Search arXiv for papers matching query.

        Args:
            query: Search query string.
            max_results: Max number of results to return.
            start: Starting index for pagination.
            sort_by: Sort order: 'relevance', 'lastUpdatedDate', 'submittedDate'.

        Returns:
            List of PaperInfo objects.
        """
        params = {
            "search_query": query,
            "start": start,
            "max_results": min(max_results, 100),
            "sortBy": sort_by,
        }
        url = f"{self.BASE_URL}?{urllib.parse.urlencode(params)}"

        try:
            req = urllib.request.Request(url, headers={"User-Agent": "DeerFlow/1.0"})
            with urllib.request.urlopen(req, timeout=30) as resp:
                xml_data = resp.read().decode("utf-8")
            return self._parse_response(xml_data)
        except Exception as e:
            logger.warning(f"arXiv API error: {e}")
            return []

    def _parse_response(self, xml_data: str) -> list[PaperInfo]:
        """Parse arXiv API XML response."""
        papers = []
        try:
            ns = {
                "atom": "http://www.w3.org/2005/Atom",
                "arxiv": "http://arxiv.org/schemas/atom",
            }
            root = ET.fromstring(xml_data)

            for entry in root.findall("atom:entry", ns):
                title_el = entry.find("atom:title", ns)
                title = title_el.text.strip().replace("\n", " ") if title_el is not None else ""

                authors = []
                for author in entry.findall("atom:author", ns):
                    name_el = author.find("atom:name", ns)
                    if name_el is not None:
                        authors.append(name_el.text.strip())

                summary_el = entry.find("atom:summary", ns)
                abstract = summary_el.text.strip().replace("\n", " ") if summary_el is not None else ""

                id_el = entry.find("atom:id", ns)
                arxiv_url = id_el.text.strip() if id_el is not None else ""
                arxiv_id = arxiv_url.split("/abs/")[-1] if "/abs/" in arxiv_url else ""

                published_el = entry.find("atom:published", ns)
                year = 0
                if published_el is not None:
                    try:
                        year = int(published_el.text[:4])
                    except (ValueError, TypeError):
                        pass

                doi = ""
                for link in entry.findall("atom:link", ns):
                    if link.get("title") == "doi":
                        doi = link.get("href", "").replace("http://dx.doi.org/", "")

                papers.append(PaperInfo(
                    title=title,
                    authors=authors[:5],
                    year=year,
                    arxiv_id=arxiv_id,
                    doi=doi,
                    abstract=abstract[:500],
                    url=arxiv_url,
                ))
        except ET.ParseError as e:
            logger.warning(f"Failed to parse arXiv XML: {e}")

        return papers


class SemanticScholarAPI:
    """Semantic Scholar API client (free tier)."""

    BASE_URL = "https://api.semanticscholar.org/graph/v1"

    def search(
        self,
        query: str,
        max_results: int = 10,
        fields: str = "title,authors,year,venue,citationCount,externalIds,abstract",
    ) -> list[PaperInfo]:
        """Search Semantic Scholar for papers.

        Args:
            query: Search query.
            max_results: Max results (default 10, max 100).
            fields: Comma-separated fields to return.

        Returns:
            List of PaperInfo objects.
        """
        params = {
            "query": query,
            "limit": min(max_results, 100),
            "fields": fields,
        }
        url = f"{self.BASE_URL}/paper/search?{urllib.parse.urlencode(params)}"

        try:
            req = urllib.request.Request(url, headers={"User-Agent": "DeerFlow/1.0"})
            with urllib.request.urlopen(req, timeout=30) as resp:
                data = json.loads(resp.read())
            return self._parse_response(data)
        except Exception as e:
            logger.warning(f"Semantic Scholar API error: {e}")
            return []

    def _parse_response(self, data: dict) -> list[PaperInfo]:
        """Parse Semantic Scholar API response."""
        papers = []
        for item in data.get("data", []):
            authors = [a.get("name", "") for a in item.get("authors", [])]
            ext_ids = item.get("externalIds", {})
            papers.append(PaperInfo(
                title=item.get("title", ""),
                authors=authors[:5],
                year=item.get("year", 0) or 0,
                venue=item.get("venue", "") or "",
                citations=item.get("citationCount", 0) or 0,
                arxiv_id=ext_ids.get("ArXiv", ""),
                doi=ext_ids.get("DOI", ""),
                abstract=item.get("abstract", "") or "",
            ))
        return papers


def search_academic(query: str, max_results: int = 10, source: str = "auto") -> list[PaperInfo]:
    """Search academic papers across available sources.

    Args:
        query: Search query string.
        max_results: Maximum number of results.
        source: 'auto', 'arxiv', or 'semantic_scholar'.

    Returns:
        Combined, deduplicated list of PaperInfo.
    """
    papers: list[PaperInfo] = []

    if source in ("auto", "arxiv"):
        arxiv = ArxivAPI()
        arxiv_results = arxiv.search(query, max_results=max_results)
        papers.extend(arxiv_results)
        logger.info(f"arXiv: found {len(arxiv_results)} papers")

    if source in ("auto", "semantic_scholar"):
        s2 = SemanticScholarAPI()
        s2_results = s2.search(query, max_results=max_results)

        existing_dois = {p.doi for p in papers if p.doi}
        for p in s2_results:
            if p.doi not in existing_dois:
                papers.append(p)
                existing_dois.add(p.doi)
        logger.info(f"Semantic Scholar: found {len(s2_results)} papers")

    papers.sort(key=lambda p: p.citations, reverse=True)
    return papers[:max_results]
from __future__ import annotations

import html
import re
import time
import xml.etree.ElementTree as ET
from datetime import date, datetime, timezone
from datetime import timedelta
from typing import Callable, Optional

import httpx

from paper_collecting.models import Paper


ATOM_NS = {"atom": "http://www.w3.org/2005/Atom", "arxiv": "http://arxiv.org/schemas/atom"}
ARXIV_API_URL = "https://export.arxiv.org/api/query"


class ArxivRateLimitError(RuntimeError):
    pass


def build_arxiv_query(
    query: Optional[str] = None,
    phrases: Optional[list[str]] = None,
    categories: Optional[list[str]] = None,
    submitted_start: Optional[date] = None,
    submitted_end: Optional[date] = None,
) -> str:
    terms = []
    if query:
        terms.append(query)
    if phrases:
        terms.extend(phrases)

    unique_terms = list(dict.fromkeys(term.strip() for term in terms if term.strip()))
    if not unique_terms:
        raise ValueError("At least one query term is required.")

    text_query = " OR ".join(f'all:"{term}"' for term in unique_terms)
    if not categories:
        base_query = text_query
    else:
        category_query = " OR ".join(f"cat:{category}" for category in categories)
        base_query = f"({text_query}) AND ({category_query})"

    if submitted_start and submitted_end:
        date_query = f"submittedDate:[{submitted_start:%Y%m%d}0000 TO {submitted_end:%Y%m%d}2359]"
        return f"({base_query}) AND {date_query}"

    return base_query


def fetch_arxiv_papers(
    query: Optional[str],
    start_date: date,
    end_date: date,
    categories: Optional[list[str]] = None,
    phrases: Optional[list[str]] = None,
    batch_size: int = 100,
    max_results: int = 500,
    delay_seconds: float = 3.0,
    max_retries: int = 3,
    rate_limit_sleep_seconds: int = 120,
    retry_callback: Optional[Callable[[str], None]] = None,
    date_shard_days: Optional[int] = None,
    checkpoint_callback: Optional[Callable[[list[Paper]], None]] = None,
    progress_callback: Optional[Callable[[date, date, int], None]] = None,
) -> list[Paper]:
    """Fetch papers from arXiv and keep only papers published in the date window."""
    if date_shard_days and date_shard_days > 0:
        return _fetch_arxiv_papers_by_date_shard(
            query=query,
            phrases=phrases,
            start_date=start_date,
            end_date=end_date,
            categories=categories,
            batch_size=batch_size,
            max_results_per_shard=max_results,
            delay_seconds=delay_seconds,
            max_retries=max_retries,
            rate_limit_sleep_seconds=rate_limit_sleep_seconds,
            retry_callback=retry_callback,
            date_shard_days=date_shard_days,
            checkpoint_callback=checkpoint_callback,
            progress_callback=progress_callback,
        )

    search_query = build_arxiv_query(query=query, phrases=phrases, categories=categories)
    return _fetch_arxiv_query(
        search_query=search_query,
        start_date=start_date,
        end_date=end_date,
        batch_size=batch_size,
        max_results=max_results,
        delay_seconds=delay_seconds,
        max_retries=max_retries,
        rate_limit_sleep_seconds=rate_limit_sleep_seconds,
        retry_callback=retry_callback,
        stop_before_start=True,
    )


def _fetch_arxiv_papers_by_date_shard(
    query: Optional[str],
    phrases: Optional[list[str]],
    start_date: date,
    end_date: date,
    categories: Optional[list[str]],
    batch_size: int,
    max_results_per_shard: int,
    delay_seconds: float,
    max_retries: int,
    rate_limit_sleep_seconds: int,
    retry_callback: Optional[Callable[[str], None]],
    date_shard_days: int,
    checkpoint_callback: Optional[Callable[[list[Paper]], None]],
    progress_callback: Optional[Callable[[date, date, int], None]],
) -> list[Paper]:
    papers_by_id: dict[str, Paper] = {}
    shard_end = end_date

    while shard_end >= start_date:
        shard_start = max(start_date, shard_end - timedelta(days=date_shard_days - 1))
        search_query = build_arxiv_query(
            query=query,
            phrases=phrases,
            categories=categories,
            submitted_start=shard_start,
            submitted_end=shard_end,
        )
        shard_papers = _fetch_arxiv_query(
            search_query=search_query,
            start_date=shard_start,
            end_date=shard_end,
            batch_size=batch_size,
            max_results=max_results_per_shard,
            delay_seconds=delay_seconds,
            max_retries=max_retries,
            rate_limit_sleep_seconds=rate_limit_sleep_seconds,
            retry_callback=retry_callback,
            stop_before_start=False,
        )
        for paper in shard_papers:
            papers_by_id[paper.arxiv_id] = paper
        if checkpoint_callback:
            checkpoint_callback(sorted(papers_by_id.values(), key=lambda paper: paper.published, reverse=True))
        if progress_callback:
            progress_callback(shard_start, shard_end, len(shard_papers))
        shard_end = shard_start - timedelta(days=1)

    return sorted(papers_by_id.values(), key=lambda paper: paper.published, reverse=True)


def _fetch_arxiv_query(
    search_query: str,
    start_date: date,
    end_date: date,
    batch_size: int,
    max_results: int,
    delay_seconds: float,
    max_retries: int,
    rate_limit_sleep_seconds: int,
    retry_callback: Optional[Callable[[str], None]],
    stop_before_start: bool,
) -> list[Paper]:
    papers: list[Paper] = []

    with httpx.Client(timeout=30.0, headers={"User-Agent": "paper-collecting/0.1"}) as client:
        for start in range(0, max_results, batch_size):
            params = {
                "search_query": search_query,
                "start": start,
                "max_results": min(batch_size, max_results - start),
                "sortBy": "submittedDate",
                "sortOrder": "descending",
            }
            response = _get_with_retry(
                client,
                ARXIV_API_URL,
                params=params,
                max_retries=max_retries,
                rate_limit_sleep_seconds=rate_limit_sleep_seconds,
                retry_callback=retry_callback,
            )
            response.raise_for_status()

            entries = ET.fromstring(response.text).findall("atom:entry", ATOM_NS)
            if not entries:
                break

            page_papers = [_parse_entry(entry) for entry in entries]
            for paper in page_papers:
                if start_date <= paper.published_date <= end_date:
                    papers.append(paper)

            oldest = min(paper.published_date for paper in page_papers)
            if stop_before_start and oldest < start_date:
                break

            time.sleep(delay_seconds)

    return papers


def _get_with_retry(
    client: httpx.Client,
    url: str,
    params: dict[str, object],
    max_retries: int,
    rate_limit_sleep_seconds: int,
    retry_callback: Optional[Callable[[str], None]],
) -> httpx.Response:
    response: Optional[httpx.Response] = None
    for attempt in range(max_retries + 1):
        try:
            response = client.get(url, params=params)
            if response.status_code not in {429, 500, 502, 503, 504}:
                return response
            if attempt == max_retries:
                if response.status_code == 429:
                    raise ArxivRateLimitError(
                        "arXiv is still returning HTTP 429 after retries. "
                        "Wait a few minutes, then retry with a smaller date window or a larger --arxiv-rate-limit-sleep-seconds."
                    )
                return response

            sleep_seconds = _retry_sleep_seconds(response, attempt, rate_limit_sleep_seconds)
            _notify_retry(
                retry_callback,
                f"arXiv returned HTTP {response.status_code}; waiting {sleep_seconds}s before retry {attempt + 1}/{max_retries}.",
            )
        except httpx.TransportError:
            if attempt == max_retries:
                raise
            sleep_seconds = min(60, 5 * (2**attempt))
            _notify_retry(
                retry_callback,
                f"arXiv network error; waiting {sleep_seconds}s before retry {attempt + 1}/{max_retries}.",
            )

        time.sleep(sleep_seconds)

    if response is None:
        raise RuntimeError("arXiv request failed before receiving a response.")
    return response


def _retry_sleep_seconds(response: httpx.Response, attempt: int, rate_limit_sleep_seconds: int) -> int:
    retry_after = response.headers.get("Retry-After")
    if retry_after and retry_after.isdigit():
        return int(retry_after)
    if response.status_code == 429:
        return min(600, rate_limit_sleep_seconds * (attempt + 1))
    return min(60, 5 * (2**attempt))


def _notify_retry(callback: Optional[Callable[[str], None]], message: str) -> None:
    if callback:
        callback(message)


def _parse_entry(entry: ET.Element) -> Paper:
    id_url = _text(entry, "atom:id")
    arxiv_id = _extract_arxiv_id(id_url)
    links = entry.findall("atom:link", ATOM_NS)
    pdf_url = None
    abs_url = id_url

    for link in links:
        title = link.attrib.get("title")
        href = link.attrib.get("href")
        if title == "pdf" and href:
            pdf_url = href
        elif link.attrib.get("rel") == "alternate" and href:
            abs_url = href

    doi = None
    doi_node = entry.find("arxiv:doi", ATOM_NS)
    if doi_node is not None and doi_node.text:
        doi = doi_node.text.strip()

    return Paper(
        arxiv_id=arxiv_id,
        title=_clean(_text(entry, "atom:title")),
        abstract=_clean(_text(entry, "atom:summary")),
        authors=[_clean(_text(author, "atom:name")) for author in entry.findall("atom:author", ATOM_NS)],
        published=_parse_datetime(_text(entry, "atom:published")),
        updated=_parse_datetime(_text(entry, "atom:updated")),
        categories=[category.attrib["term"] for category in entry.findall("atom:category", ATOM_NS) if "term" in category.attrib],
        pdf_url=pdf_url,
        abs_url=abs_url,
        doi=doi,
    )


def _text(node: ET.Element, path: str) -> str:
    child = node.find(path, ATOM_NS)
    return child.text if child is not None and child.text else ""


def _clean(value: str) -> str:
    return re.sub(r"\s+", " ", html.unescape(value)).strip()


def _parse_datetime(value: str) -> datetime:
    return datetime.fromisoformat(value.replace("Z", "+00:00")).astimezone(timezone.utc)


def _extract_arxiv_id(id_url: str) -> str:
    marker = "/abs/"
    if marker in id_url:
        return id_url.rstrip("/").split(marker, 1)[1]
    return id_url.rstrip("/").split("/")[-1]

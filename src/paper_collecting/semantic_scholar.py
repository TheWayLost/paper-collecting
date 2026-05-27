from __future__ import annotations

import os
import re
import time
from collections.abc import Iterable
from typing import Callable, Optional

import httpx

from paper_collecting.models import Paper
from paper_collecting.ranking import compute_importance_score


GRAPH_API_URL = "https://api.semanticscholar.org/graph/v1/paper"
BATCH_API_URL = f"{GRAPH_API_URL}/batch"
AUTHOR_BATCH_API_URL = "https://api.semanticscholar.org/graph/v1/author/batch"
FIELDS = "paperId,citationCount,influentialCitationCount,authors"
AUTHOR_FIELDS = "name,hIndex,citationCount,paperCount"


class SemanticScholarRateLimitError(RuntimeError):
    pass


class SemanticScholarApiKeyRequiredError(RuntimeError):
    pass


def enrich_with_semantic_scholar(
    papers: Iterable[Paper],
    delay_seconds: float = 3.0,
    max_retries: int = 3,
    batch_size: int = 100,
    rate_limit_sleep_seconds: int = 120,
    min_request_interval_seconds: float = 1.2,
    include_author_metrics: bool = True,
    require_api_key: bool = True,
    progress_callback: Optional[Callable[[int], None]] = None,
    warning_callback: Optional[Callable[[str], None]] = None,
) -> list[Paper]:
    api_key = os.getenv("SEMANTIC_SCHOLAR_API_KEY")
    paper_list = list(papers)
    if require_api_key and not api_key and paper_list:
        raise SemanticScholarApiKeyRequiredError(
            "Semantic Scholar enrichment is disabled without SEMANTIC_SCHOLAR_API_KEY. "
            "The anonymous public pool is heavily shared and is currently returning HTTP 429. "
            "Create a local .env file in the project root, add SEMANTIC_SCHOLAR_API_KEY there, "
            "then retry from --input-jsonl. Do not put secrets in .env.example."
        )

    headers = {"x-api-key": api_key} if api_key else {}
    enriched: list[Paper] = []
    rate_limiter = SemanticScholarRateLimiter(min_interval_seconds=min_request_interval_seconds)

    with httpx.Client(timeout=30.0, headers=headers) as client:
        for chunk_start in range(0, len(paper_list), batch_size):
            chunk = paper_list[chunk_start : chunk_start + batch_size]
            data_by_arxiv_id = _lookup_papers_batch(
                client,
                chunk,
                max_retries=max_retries,
                rate_limit_sleep_seconds=rate_limit_sleep_seconds,
                rate_limiter=rate_limiter,
                warning_callback=warning_callback,
            )
            author_ids_by_arxiv_id = _collect_author_ids(chunk, data_by_arxiv_id)
            if include_author_metrics:
                author_h_indexes = _lookup_author_h_indexes(
                    client,
                    author_ids=sorted({author_id for ids in author_ids_by_arxiv_id.values() for author_id in ids}),
                    max_retries=max_retries,
                    rate_limit_sleep_seconds=rate_limit_sleep_seconds,
                    rate_limiter=rate_limiter,
                    batch_size=batch_size,
                    warning_callback=warning_callback,
                )
            else:
                author_h_indexes = {}

            for paper in chunk:
                data = data_by_arxiv_id.get(paper.arxiv_id)
                if data:
                    paper.citation_count = data.get("citationCount")
                    paper.influential_citation_count = data.get("influentialCitationCount")
                    paper.semantic_scholar_paper_id = data.get("paperId")
                    paper.semantic_scholar_author_ids = author_ids_by_arxiv_id.get(paper.arxiv_id, [])
                    if include_author_metrics:
                        paper.author_h_indexes = [
                            author_h_indexes[author_id]
                            for author_id in paper.semantic_scholar_author_ids
                            if author_id in author_h_indexes
                        ]
                        if paper.author_h_indexes:
                            paper.max_author_h_index = max(paper.author_h_indexes)
                            paper.mean_author_h_index = round(sum(paper.author_h_indexes) / len(paper.author_h_indexes), 2)
                    paper.importance_score = compute_importance_score(paper)
                enriched.append(paper)

            if progress_callback:
                progress_callback(len(chunk))
            time.sleep(delay_seconds)

    return enriched


class SemanticScholarRateLimiter:
    def __init__(self, min_interval_seconds: float) -> None:
        self.min_interval_seconds = min_interval_seconds
        self.last_request_at: Optional[float] = None

    def wait(self) -> None:
        if self.last_request_at is None:
            self.last_request_at = time.monotonic()
            return

        elapsed = time.monotonic() - self.last_request_at
        sleep_seconds = self.min_interval_seconds - elapsed
        if sleep_seconds > 0:
            time.sleep(sleep_seconds)
        self.last_request_at = time.monotonic()


def _lookup_papers_batch(
    client: httpx.Client,
    papers: list[Paper],
    max_retries: int,
    rate_limit_sleep_seconds: int,
    rate_limiter: SemanticScholarRateLimiter,
    warning_callback: Optional[Callable[[str], None]],
) -> dict[str, dict]:
    if not papers:
        return {}

    ids = [f"ARXIV:{_semantic_scholar_arxiv_id(paper.arxiv_id)}" for paper in papers]
    response = _post_with_rate_limit_retry(
        client,
        BATCH_API_URL,
        params={"fields": FIELDS},
        json={"ids": ids},
        max_retries=max_retries,
        rate_limit_sleep_seconds=rate_limit_sleep_seconds,
        rate_limiter=rate_limiter,
        warning_callback=warning_callback,
    )
    if response.status_code == 400:
        if len(papers) == 1:
            _warn(
                warning_callback,
                f"Skipping Semantic Scholar paper lookup for {papers[0].arxiv_id}: {response.text[:300]}",
            )
            return {}

        midpoint = len(papers) // 2
        left = _lookup_papers_batch(
            client,
            papers[:midpoint],
            max_retries,
            rate_limit_sleep_seconds,
            rate_limiter,
            warning_callback,
        )
        right = _lookup_papers_batch(
            client,
            papers[midpoint:],
            max_retries,
            rate_limit_sleep_seconds,
            rate_limiter,
            warning_callback,
        )
        return {**left, **right}

    response.raise_for_status()
    results = response.json()

    data_by_arxiv_id: dict[str, dict] = {}
    for paper, data in zip(papers, results):
        if data:
            data_by_arxiv_id[paper.arxiv_id] = data
    return data_by_arxiv_id


def _semantic_scholar_arxiv_id(arxiv_id: str) -> str:
    return re.sub(r"v\d+$", "", arxiv_id)


def _collect_author_ids(papers: list[Paper], data_by_arxiv_id: dict[str, dict]) -> dict[str, list[str]]:
    author_ids_by_arxiv_id: dict[str, list[str]] = {}
    for paper in papers:
        data = data_by_arxiv_id.get(paper.arxiv_id)
        if not data:
            continue
        author_ids = []
        for author in data.get("authors") or []:
            author_id = author.get("authorId")
            if author_id:
                author_ids.append(str(author_id))
        author_ids_by_arxiv_id[paper.arxiv_id] = author_ids
    return author_ids_by_arxiv_id


def _lookup_author_h_indexes(
    client: httpx.Client,
    author_ids: list[str],
    max_retries: int,
    rate_limit_sleep_seconds: int,
    rate_limiter: SemanticScholarRateLimiter,
    batch_size: int,
    warning_callback: Optional[Callable[[str], None]],
) -> dict[str, int]:
    h_indexes: dict[str, int] = {}
    if not author_ids:
        return h_indexes

    for chunk_start in range(0, len(author_ids), batch_size):
        chunk = author_ids[chunk_start : chunk_start + batch_size]
        response = _post_with_rate_limit_retry(
            client,
            AUTHOR_BATCH_API_URL,
            params={"fields": AUTHOR_FIELDS},
            json={"ids": chunk},
            max_retries=max_retries,
            rate_limit_sleep_seconds=rate_limit_sleep_seconds,
            rate_limiter=rate_limiter,
            warning_callback=warning_callback,
        )
        if response.status_code == 400:
            if len(chunk) == 1:
                _warn(
                    warning_callback,
                    f"Skipping Semantic Scholar author lookup for {chunk[0]}: {response.text[:300]}",
                )
                continue

            midpoint = len(chunk) // 2
            h_indexes.update(
                _lookup_author_h_indexes(
                    client,
                    chunk[:midpoint],
                    max_retries,
                    rate_limit_sleep_seconds,
                    rate_limiter,
                    batch_size,
                    warning_callback,
                )
            )
            h_indexes.update(
                _lookup_author_h_indexes(
                    client,
                    chunk[midpoint:],
                    max_retries,
                    rate_limit_sleep_seconds,
                    rate_limiter,
                    batch_size,
                    warning_callback,
                )
            )
            continue

        response.raise_for_status()
        for author_id, data in zip(chunk, response.json()):
            if data and data.get("hIndex") is not None:
                h_indexes[author_id] = data["hIndex"]
    return h_indexes


def _post_with_rate_limit_retry(
    client: httpx.Client,
    url: str,
    params: dict[str, str],
    json: dict[str, list[str]],
    max_retries: int,
    rate_limit_sleep_seconds: int,
    rate_limiter: SemanticScholarRateLimiter,
    warning_callback: Optional[Callable[[str], None]],
) -> httpx.Response:
    for attempt in range(max_retries + 1):
        rate_limiter.wait()
        response = client.post(url, params=params, json=json)
        if response.status_code != 429:
            return response
        if attempt == max_retries:
            raise SemanticScholarRateLimitError(
                "Semantic Scholar is still returning HTTP 429 after retries. "
                "Wait a few minutes, then retry with a smaller --metric-batch-size or larger --metric-rate-limit-sleep-seconds."
            )

        sleep_seconds = _rate_limit_sleep_seconds(response, attempt, rate_limit_sleep_seconds)
        _warn(
            warning_callback,
            f"Semantic Scholar returned HTTP 429; waiting {sleep_seconds}s before retry {attempt + 1}/{max_retries}.",
        )
        time.sleep(sleep_seconds)

    return response


def _rate_limit_sleep_seconds(response: httpx.Response, attempt: int, rate_limit_sleep_seconds: int) -> int:
    retry_after = response.headers.get("Retry-After")
    if retry_after and retry_after.isdigit():
        return int(retry_after)
    return min(900, rate_limit_sleep_seconds * (attempt + 1))


def _warn(callback: Optional[Callable[[str], None]], message: str) -> None:
    if callback:
        callback(message)

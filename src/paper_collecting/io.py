from __future__ import annotations

import csv
import json
from pathlib import Path

from paper_collecting.models import Paper


def write_jsonl(path: Path, papers: list[Paper]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        for paper in papers:
            file.write(paper.model_dump_json() + "\n")


def write_csv(path: Path, papers: list[Paper]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "rank",
        "importance_score",
        "importance_citation",
        "importance_influential_citation",
        "importance_citation_velocity",
        "importance_influential_velocity",
        "importance_author_track_record",
        "importance_recency",
        "importance_paper_type_signal",
        "title",
        "arxiv_id",
        "published",
        "citation_count",
        "influential_citation_count",
        "max_author_h_index",
        "mean_author_h_index",
        "is_relevant",
        "relevance_score",
        "topic_summary",
        "relevance_reason",
        "llm_error",
        "abs_url",
        "pdf_url",
    ]
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for index, paper in enumerate(papers, start=1):
            writer.writerow(
                {
                    "rank": index,
                    "importance_score": paper.importance_score,
                    "importance_citation": paper.importance_components.get("citation"),
                    "importance_influential_citation": paper.importance_components.get("influential_citation"),
                    "importance_citation_velocity": paper.importance_components.get("citation_velocity"),
                    "importance_influential_velocity": paper.importance_components.get("influential_velocity"),
                    "importance_author_track_record": paper.importance_components.get("author_track_record"),
                    "importance_recency": paper.importance_components.get("recency"),
                    "importance_paper_type_signal": paper.importance_components.get("paper_type_signal"),
                    "title": paper.title,
                    "arxiv_id": paper.arxiv_id,
                    "published": paper.published.date().isoformat(),
                    "citation_count": paper.citation_count,
                    "influential_citation_count": paper.influential_citation_count,
                    "max_author_h_index": paper.max_author_h_index,
                    "mean_author_h_index": paper.mean_author_h_index,
                    "is_relevant": paper.is_relevant,
                    "relevance_score": paper.relevance_score,
                    "topic_summary": paper.topic_summary,
                    "relevance_reason": paper.relevance_reason,
                    "llm_error": paper.llm_error,
                    "abs_url": str(paper.abs_url) if paper.abs_url else "",
                    "pdf_url": str(paper.pdf_url) if paper.pdf_url else "",
                }
            )


def read_jsonl(path: Path) -> list[Paper]:
    with path.open("r", encoding="utf-8") as file:
        return [Paper.model_validate(json.loads(line)) for line in file if line.strip()]

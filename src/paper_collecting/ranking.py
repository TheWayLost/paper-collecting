from __future__ import annotations

import math
from datetime import date
from typing import Optional

from paper_collecting.models import Paper


def compute_importance_score(paper: Paper, as_of_date: Optional[date] = None) -> float:
    components = compute_importance_components(paper, as_of_date=as_of_date)
    paper.importance_components = components
    return round(sum(components.values()), 4)


def compute_importance_components(paper: Paper, as_of_date: Optional[date] = None) -> dict[str, float]:
    """A transparent heuristic for triage, not a research-quality impact metric."""
    today = as_of_date or date.today()
    age_days = max(1, (today - paper.published_date).days)
    age_months = max(age_days / 30.4375, 1.0)

    citations = paper.citation_count or 0
    influential = paper.influential_citation_count or 0
    max_h = paper.max_author_h_index or 0
    mean_h = paper.mean_author_h_index or 0.0

    citation_score = math.log1p(citations) * 4.0
    influential_score = math.log1p(influential) * 7.0
    citation_velocity_score = math.log1p(citations / age_months) * 7.0
    influential_velocity_score = math.log1p(influential / age_months) * 9.0
    author_score = (math.log1p(max_h) * 1.6) + (math.log1p(mean_h) * 1.2)
    recency_score = max(0.0, 1.0 - age_days / 365.0) * 5.0
    paper_type_score = _paper_type_signal_score(paper)

    return {
        "citation": round(citation_score, 4),
        "influential_citation": round(influential_score, 4),
        "citation_velocity": round(citation_velocity_score, 4),
        "influential_velocity": round(influential_velocity_score, 4),
        "author_track_record": round(author_score, 4),
        "recency": round(recency_score, 4),
        "paper_type_signal": round(paper_type_score, 4),
    }


def _paper_type_signal_score(paper: Paper) -> float:
    text = f"{paper.title} {paper.abstract}".lower()
    score = 0.0
    weighted_keywords = {
        "survey": 1.5,
        "benchmark": 1.2,
        "dataset": 1.2,
        "state-of-the-art": 1.0,
        "sota": 0.8,
        "real-time": 0.8,
        "open-source": 0.8,
        "code": 0.5,
        "large-scale": 0.7,
        "foundation model": 0.8,
    }
    for keyword, weight in weighted_keywords.items():
        if keyword in text:
            score += weight
    return min(score, 3.0)

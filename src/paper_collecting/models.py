from __future__ import annotations

from datetime import date, datetime
from typing import Optional

from pydantic import BaseModel, Field, HttpUrl


class Paper(BaseModel):
    arxiv_id: str
    title: str
    abstract: str
    authors: list[str]
    published: datetime
    updated: Optional[datetime] = None
    categories: list[str] = Field(default_factory=list)
    pdf_url: Optional[HttpUrl] = None
    abs_url: Optional[HttpUrl] = None
    doi: Optional[str] = None

    citation_count: Optional[int] = None
    influential_citation_count: Optional[int] = None
    semantic_scholar_paper_id: Optional[str] = None
    semantic_scholar_author_ids: list[str] = Field(default_factory=list)
    author_h_indexes: list[int] = Field(default_factory=list)
    max_author_h_index: Optional[int] = None
    mean_author_h_index: Optional[float] = None
    importance_score: Optional[float] = None
    importance_components: dict[str, float] = Field(default_factory=dict)

    is_relevant: Optional[bool] = None
    relevance_score: Optional[int] = None
    topic_summary: Optional[str] = None
    relevance_reason: Optional[str] = None
    llm_error: Optional[str] = None

    @property
    def published_date(self) -> date:
        return self.published.date()

    @property
    def rank_score(self) -> float:
        return self.importance_score or float(self.citation_count or 0)


class LlmJudgement(BaseModel):
    is_relevant: bool
    relevance_score: int = Field(ge=1, le=10)
    topic_summary: str = Field(max_length=80)
    reason: str = Field(default="", max_length=240)

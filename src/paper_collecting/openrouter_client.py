from __future__ import annotations

import json
import os
import re
import time
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Callable, Optional

import httpx

from paper_collecting.models import LlmJudgement, Paper


OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"


def filter_with_openrouter(
    papers: Iterable[Paper],
    topic: str,
    model: Optional[str] = None,
    delay_seconds: float = 0.5,
    limit: Optional[int] = None,
    min_relevance_score: int = 7,
    concurrency: int = 4,
    progress_callback: Optional[Callable[[int], None]] = None,
) -> list[Paper]:
    api_key = os.getenv("OPENROUTER_API_KEY")
    if not api_key:
        raise RuntimeError("OPENROUTER_API_KEY is required when --llm-filter is enabled.")

    selected_model = model or os.getenv("OPENROUTER_MODEL") or "deepseek/deepseek-v4-flash"
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "HTTP-Referer": "https://github.com/local/paper-collecting",
        "X-Title": "paper-collecting",
    }

    paper_list = list(papers)
    if limit is not None:
        paper_list = paper_list[:limit]

    judged_by_index: dict[int, Paper] = {}
    with ThreadPoolExecutor(max_workers=max(1, concurrency)) as executor:
        futures = {
            executor.submit(_judge_paper_with_client, headers, selected_model, topic, paper, delay_seconds): (index, paper)
            for index, paper in enumerate(paper_list)
        }

        for future in as_completed(futures):
            index, paper = futures[future]
            try:
                judgement = future.result()
                paper.is_relevant = judgement.is_relevant
                paper.relevance_score = judgement.relevance_score
                paper.topic_summary = judgement.topic_summary
                paper.relevance_reason = judgement.reason
                paper.llm_error = None
            except Exception as exc:
                paper.is_relevant = False
                paper.relevance_score = None
                paper.topic_summary = None
                paper.relevance_reason = None
                paper.llm_error = f"{type(exc).__name__}: {str(exc)[:500]}"
            judged_by_index[index] = paper
            if progress_callback:
                progress_callback(1)

    judged = [judged_by_index[index] for index in sorted(judged_by_index)]
    return [paper for paper in judged if (paper.relevance_score or 0) >= min_relevance_score]


def _judge_paper_with_client(
    headers: dict[str, str],
    model: str,
    topic: str,
    paper: Paper,
    delay_seconds: float,
) -> LlmJudgement:
    if delay_seconds > 0:
        time.sleep(delay_seconds)
    with httpx.Client(timeout=60.0, headers=headers) as client:
        last_error: Optional[Exception] = None
        for attempt in range(3):
            try:
                return _judge_paper(client, model, topic, paper)
            except Exception as exc:
                last_error = exc
                time.sleep(1 + attempt * 2)
        raise RuntimeError(f"OpenRouter judgement failed after retries: {last_error}") from last_error


def _judge_paper(client: httpx.Client, model: str, topic: str, paper: Paper) -> LlmJudgement:
    prompt = f"""You need to triage an academic paper for a literature collection.

Target topic:
{topic}

Paper title:
{paper.title}

Abstract:
{paper.abstract}

Return strict JSON with:
- relevance_score: integer from 1 to 10
- is_relevant: boolean, true only if relevance_score >= 7
- topic_summary: concise Chinese phrase, no more than 10 tokens
- reason: one concise Chinese sentence

Scoring rubric:
1-2: unrelated; only shares generic ML/graphics words.
3-4: adjacent area, but not useful for the target topic.
5-6: partially relevant; background or weak connection.
7-8: clearly relevant; likely worth reading.
9-10: central, high-priority paper for this exact topic.

Be strict. Do not reward hype words. Prefer concrete methods, tasks, datasets, or evaluations connected to the target topic.
"""
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": "You are a precise academic paper triage assistant. Return only valid JSON."},
            {"role": "user", "content": prompt},
        ],
        "temperature": 0,
        "response_format": {"type": "json_object"},
    }
    response = client.post(OPENROUTER_URL, json=payload)
    response.raise_for_status()
    response_data = response.json()
    message = response_data["choices"][0].get("message") or {}
    content = message.get("content")
    if not content:
        raise ValueError(f"OpenRouter returned empty message content: {json.dumps(response_data)[:800]}")

    return LlmJudgement.model_validate(_loads_json_object(content))


def _loads_json_object(content: str) -> dict:
    try:
        return json.loads(content)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", content, flags=re.DOTALL)
        if not match:
            raise
        return json.loads(match.group(0))

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path
from typing import List, Optional

import typer
from dotenv import load_dotenv
from rich.progress import BarColumn, Progress, TaskProgressColumn, TextColumn, TimeElapsedColumn, TimeRemainingColumn

from paper_collecting.arxiv_client import ArxivRateLimitError, fetch_arxiv_papers
from paper_collecting.io import read_jsonl, write_csv, write_jsonl
from paper_collecting.openrouter_client import filter_with_openrouter
from paper_collecting.presets import get_preset
from paper_collecting.semantic_scholar import (
    SemanticScholarApiKeyRequiredError,
    SemanticScholarRateLimitError,
    enrich_with_semantic_scholar,
)


app = typer.Typer(help="Collect, rank, and filter arXiv papers.")


@app.callback()
def main() -> None:
    """Collect, rank, and filter arXiv papers."""


@app.command()
def collect(
    start: str = typer.Option(..., "--start", help="Start date, YYYY-MM-DD."),
    end: str = typer.Option(..., "--end", help="End date, YYYY-MM-DD."),
    query: Optional[str] = typer.Option(None, "--query", "-q", help="Keyword or topic query."),
    preset: Optional[str] = typer.Option(None, "--preset", help="Built-in preset, for example ai-rendering."),
    category: Optional[List[str]] = typer.Option(None, "--category", "-c", help="arXiv category such as cs.CL."),
    max_results: int = typer.Option(500, "--max-results", help="Maximum arXiv results to scan per date shard."),
    date_shard_days: int = typer.Option(31, "--date-shard-days", help="Split arXiv collection into N-day windows."),
    arxiv_delay_seconds: float = typer.Option(3.0, "--arxiv-delay-seconds", help="Delay between arXiv API requests."),
    arxiv_max_retries: int = typer.Option(5, "--arxiv-max-retries", help="Retries for transient arXiv network errors."),
    arxiv_rate_limit_sleep_seconds: int = typer.Option(120, "--arxiv-rate-limit-sleep-seconds", help="Base wait time for arXiv HTTP 429 responses."),
    skip_metrics: bool = typer.Option(False, "--skip-metrics", help="Skip Semantic Scholar citation lookup."),
    metric_delay_seconds: float = typer.Option(3.0, "--metric-delay-seconds", help="Delay between Semantic Scholar requests."),
    metric_max_retries: int = typer.Option(3, "--metric-max-retries", help="Retries for Semantic Scholar 429 responses."),
    metric_batch_size: int = typer.Option(100, "--metric-batch-size", help="Semantic Scholar papers per batch request."),
    metric_rate_limit_sleep_seconds: int = typer.Option(120, "--metric-rate-limit-sleep-seconds", help="Base wait time for Semantic Scholar HTTP 429 responses."),
    metric_min_request_interval_seconds: float = typer.Option(1.2, "--metric-min-request-interval-seconds", help="Minimum seconds between any two Semantic Scholar requests."),
    allow_anonymous_semantic_scholar: bool = typer.Option(False, "--allow-anonymous-semantic-scholar", help="Allow Semantic Scholar requests without an API key."),
    skip_author_metrics: bool = typer.Option(False, "--skip-author-metrics", help="Skip Semantic Scholar author h-index lookup."),
    llm_filter: bool = typer.Option(False, "--llm-filter", help="Use OpenRouter to judge topical relevance."),
    llm_limit: Optional[int] = typer.Option(None, "--llm-limit", help="Only judge the first N papers after ranking."),
    llm_min_relevance_score: int = typer.Option(7, "--llm-min-relevance-score", help="Keep papers with relevance score >= this value."),
    llm_delay_seconds: float = typer.Option(0.5, "--llm-delay-seconds", help="Delay between OpenRouter requests."),
    llm_concurrency: int = typer.Option(4, "--llm-concurrency", help="Number of concurrent OpenRouter requests."),
    model: Optional[str] = typer.Option(None, "--model", help="OpenRouter model id."),
    output_dir: Path = typer.Option(Path("outputs"), "--output-dir", "-o", help="Directory for outputs."),
    input_jsonl: Optional[Path] = typer.Option(None, "--input-jsonl", help="Use an existing JSONL file instead of fetching arXiv."),
) -> None:
    load_dotenv()
    start_date = _parse_date_option(start, "--start")
    end_date = _parse_date_option(end, "--end")
    if start_date > end_date:
        raise typer.BadParameter("--start must be earlier than or equal to --end")

    preset_config = None
    if preset:
        try:
            preset_config = get_preset(preset)
        except ValueError as exc:
            raise typer.BadParameter(str(exc)) from exc

    phrases = []
    if preset_config:
        phrases.extend(preset_config.phrases)
    if query:
        phrases.insert(0, query)
    if not phrases:
        raise typer.BadParameter("Either --query or --preset is required.")

    topic = query or (preset_config.topic if preset_config else phrases[0])
    resolved_categories = category or (preset_config.categories if preset_config else None)
    stem = _safe_stem(topic, start_date, end_date)
    arxiv_checkpoint_path = output_dir / f"{stem}.arxiv.jsonl"

    if input_jsonl:
        typer.echo(f"Reading papers from {input_jsonl}...")
        papers = read_jsonl(input_jsonl)
        typer.echo(f"Loaded {len(papers)} papers.")
    else:
        typer.echo(f"Fetching arXiv papers for {topic!r} from {start_date} to {end_date}...")
        if resolved_categories:
            typer.echo(f"Using categories: {', '.join(resolved_categories)}")

        def write_arxiv_checkpoint(checkpoint_papers: list) -> None:
            write_jsonl(arxiv_checkpoint_path, checkpoint_papers)

        total_days = (end_date - start_date).days + 1
        with _make_progress() as progress:
            arxiv_task = progress.add_task("arXiv date window", total=total_days)
            completed_until = end_date + timedelta(days=1)

            def update_arxiv_progress(shard_start: date, shard_end: date, _paper_count: int) -> None:
                nonlocal completed_until
                days_done = (completed_until - shard_start).days
                progress.update(
                    arxiv_task,
                    advance=max(0, days_done),
                    description=f"arXiv {shard_start.isoformat()}..{shard_end.isoformat()}",
                )
                completed_until = shard_start

            try:
                papers = fetch_arxiv_papers(
                    query=None,
                    phrases=phrases,
                    start_date=start_date,
                    end_date=end_date,
                    categories=resolved_categories,
                    max_results=max_results,
                    delay_seconds=arxiv_delay_seconds,
                    max_retries=arxiv_max_retries,
                    rate_limit_sleep_seconds=arxiv_rate_limit_sleep_seconds,
                    retry_callback=progress.console.print,
                    date_shard_days=date_shard_days,
                    checkpoint_callback=write_arxiv_checkpoint,
                    progress_callback=update_arxiv_progress,
                )
            except ArxivRateLimitError as exc:
                raise typer.BadParameter(str(exc)) from exc
        write_jsonl(arxiv_checkpoint_path, papers)
        typer.echo(f"Found {len(papers)} papers in date window.")
        typer.echo(f"Wrote arXiv checkpoint {arxiv_checkpoint_path}")

    if skip_metrics:
        typer.echo("Skipping Semantic Scholar citation metrics.")
    else:
        typer.echo("Enriching with Semantic Scholar citation metrics...")
        with _make_progress() as progress:
            semantic_task = progress.add_task("Semantic Scholar papers", total=len(papers))

            def update_semantic_progress(paper_count: int) -> None:
                progress.update(semantic_task, advance=paper_count)

            try:
                papers = enrich_with_semantic_scholar(
                    papers,
                    delay_seconds=metric_delay_seconds,
                    max_retries=metric_max_retries,
                    batch_size=metric_batch_size,
                    rate_limit_sleep_seconds=metric_rate_limit_sleep_seconds,
                    min_request_interval_seconds=metric_min_request_interval_seconds,
                    include_author_metrics=not skip_author_metrics,
                    require_api_key=not allow_anonymous_semantic_scholar,
                    progress_callback=update_semantic_progress,
                    warning_callback=progress.console.print,
                )
            except SemanticScholarApiKeyRequiredError as exc:
                raise typer.BadParameter(str(exc)) from exc
            except SemanticScholarRateLimitError as exc:
                raise typer.BadParameter(str(exc)) from exc
        papers.sort(key=lambda paper: paper.rank_score, reverse=True)

    if llm_filter:
        typer.echo("Judging topical relevance with OpenRouter...")
        total_llm_papers = min(len(papers), llm_limit) if llm_limit is not None else len(papers)
        with _make_progress() as progress:
            llm_task = progress.add_task("OpenRouter abstract scoring", total=total_llm_papers)

            def update_llm_progress(paper_count: int) -> None:
                progress.update(llm_task, advance=paper_count)

            papers = filter_with_openrouter(
                papers,
                topic=topic,
                model=model,
                delay_seconds=llm_delay_seconds,
                limit=llm_limit,
                min_relevance_score=llm_min_relevance_score,
                concurrency=llm_concurrency,
                progress_callback=update_llm_progress,
            )

    jsonl_path = output_dir / f"{stem}.jsonl"
    csv_path = output_dir / f"{stem}.csv"
    write_jsonl(jsonl_path, papers)
    write_csv(csv_path, papers)
    typer.echo(f"Wrote {jsonl_path} and {csv_path}")


def _safe_stem(query: str, start: date, end: date) -> str:
    safe_query = "".join(char if char.isalnum() else "-" for char in query.lower()).strip("-")
    safe_query = "-".join(part for part in safe_query.split("-") if part)[:80]
    return f"{safe_query}-{start.isoformat()}-{end.isoformat()}"


def _parse_date_option(value: str, option_name: str) -> date:
    try:
        return date.fromisoformat(value)
    except ValueError as exc:
        raise typer.BadParameter(f"{option_name} must use YYYY-MM-DD format") from exc


def _make_progress() -> Progress:
    return Progress(
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TaskProgressColumn(),
        TimeElapsedColumn(),
        TimeRemainingColumn(),
    )


if __name__ == "__main__":
    app()

# paper-collecting

A small CLI tool for collecting papers from arXiv, ranking them with citation/impact signals, and optionally using an LLM to judge whether each paper really matches a topic.

Current default topic preset: **AI rendering**.

## What It Does

1. Search arXiv by topic keywords and categories.
2. Collect papers within a date range.
3. Query Semantic Scholar for citation and author impact signals.
4. Rank papers with an explainable `importance_score`.
5. Optionally ask an OpenRouter model to score topic relevance from title + abstract.
6. Export CSV and JSONL files.

## Install

```powershell
git clone https://github.com/TheWayLost/paper-collecting
cd paper-collecting
python -m pip install -e .
Copy-Item .env.example .env
```

Edit `.env`:

```dotenv
SEMANTIC_SCHOLAR_API_KEY=...
OPENROUTER_API_KEY=...
OPENROUTER_MODEL=deepseek/deepseek-v4-flash
```

Semantic Scholar API key:

<https://www.semanticscholar.org/product/api>

OpenRouter:

<https://openrouter.ai/>

Do not commit `.env`.

## Quick Use

Run the full pipeline for AI rendering papers from `2022-05-27` to `2026-05-27`:

```powershell
paper-collecting collect `
  --preset ai-rendering `
  --start 2022-05-27 `
  --end 2026-05-27 `
  --date-shard-days 7 `
  --max-results 1000 `
  --arxiv-delay-seconds 10 `
  --arxiv-max-retries 8 `
  --arxiv-rate-limit-sleep-seconds 180 `
  --metric-batch-size 25 `
  --metric-delay-seconds 3 `
  --metric-min-request-interval-seconds 1.2 `
  --llm-filter `
  --llm-limit 500 `
  --llm-min-relevance-score 7 `
  --llm-delay-seconds 0 `
  --llm-concurrency 8 `
  --model deepseek/deepseek-v4-flash
```

Outputs:

```text
outputs/ai-rendering-2022-05-27-2026-05-27.arxiv.jsonl
outputs/ai-rendering-2022-05-27-2026-05-27.jsonl
outputs/ai-rendering-2022-05-27-2026-05-27.csv
```

## Safer Step-by-Step Use

For long date ranges, step-by-step is more reliable.

### 1. Collect arXiv Papers

```powershell
paper-collecting collect `
  --preset ai-rendering `
  --start 2022-05-27 `
  --end 2026-05-27 `
  --date-shard-days 7 `
  --max-results 1000 `
  --arxiv-delay-seconds 10 `
  --skip-metrics
```

This creates:

```text
outputs/ai-rendering-2022-05-27-2026-05-27.arxiv.jsonl
```

### 2. Add Semantic Scholar Metrics

```powershell
paper-collecting collect `
  --preset ai-rendering `
  --start 2022-05-27 `
  --end 2026-05-27 `
  --input-jsonl outputs/ai-rendering-2022-05-27-2026-05-27.arxiv.jsonl `
  --metric-batch-size 25 `
  --metric-delay-seconds 3 `
  --metric-min-request-interval-seconds 1.2
```

### 3. Run LLM Relevance Scoring

```powershell
paper-collecting collect `
  --preset ai-rendering `
  --start 2022-05-27 `
  --end 2026-05-27 `
  --input-jsonl outputs/ai-rendering-2022-05-27-2026-05-27.jsonl `
  --skip-metrics `
  --llm-filter `
  --llm-limit 500 `
  --llm-min-relevance-score 7 `
  --llm-delay-seconds 0 `
  --llm-concurrency 8 `
  --model deepseek/deepseek-v4-flash
```

## Presets

The AI rendering preset is defined in:

```text
src/paper_collecting/presets.py
```

Edit `phrases=[...]` to change the keywords.

Current preset searches terms like:

```text
AI rendering
neural rendering
generative rendering
inverse rendering
NeRF
Gaussian splatting
scene generation
neural illumination
neural relighting
neural materials
neural appearance
AI-assisted rendering
```

Default arXiv categories:

```text
cs.CV, cs.GR, cs.AI, eess.IV
```

## Output

CSV is for reading and sorting in Excel/Sheets.

JSONL keeps the full structured data.

Important CSV columns:

- `title`
- `arxiv_id`
- `published`
- `citation_count`
- `influential_citation_count`
- `max_author_h_index`
- `importance_score`
- `relevance_score`
- `topic_summary`
- `relevance_reason`
- `abs_url`
- `pdf_url`

## Notes

- arXiv is queried by date shards, newest first.
- Semantic Scholar is rate limited. The default interval is set to stay below 1 request/second.
- LLM scoring can be slow, so use `--llm-limit` to score only the top-ranked papers.
- If a long run fails, use the generated `.jsonl` checkpoint with `--input-jsonl` to continue.

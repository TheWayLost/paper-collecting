from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class SearchPreset:
    name: str
    topic: str
    phrases: list[str]
    categories: list[str]


AI_RENDERING = SearchPreset(
    name="ai-rendering",
    topic="AI rendering",
    phrases=[
        "AI rendering",
        "neural rendering",
        "generative rendering",
        "inverse rendering",
        "NeRF",
        "Gaussian splatting",
        "scene generation",
        "neural illumination",
        "neural relighting",
        "neural materials",
        "neural appearance",
        "AI-assisted rendering",
    ],
    categories=["cs.CV", "cs.GR", "cs.AI", "eess.IV"],
)


PRESETS = {
    AI_RENDERING.name: AI_RENDERING,
}


def get_preset(name: str) -> SearchPreset:
    try:
        return PRESETS[name]
    except KeyError as exc:
        available = ", ".join(sorted(PRESETS))
        raise ValueError(f"Unknown preset {name!r}. Available presets: {available}") from exc

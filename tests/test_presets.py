from paper_collecting.arxiv_client import build_arxiv_query
from paper_collecting.presets import get_preset


def test_ai_rendering_preset_query_contains_core_terms() -> None:
    preset = get_preset("ai-rendering")

    query = build_arxiv_query(phrases=preset.phrases, categories=preset.categories)

    assert 'all:"neural rendering"' in query
    assert 'all:"NeRF"' in query
    assert 'all:"3D Gaussian Splatting"' in query
    assert 'cat:cs.CV' in query
    assert 'cat:cs.GR' in query

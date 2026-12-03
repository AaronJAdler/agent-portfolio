import math

from repo_assistant.embeddings import HashEmbedder


def _cos(a, b):
    return sum(x * y for x, y in zip(a, b, strict=True))


def test_hash_embedder_is_deterministic_and_normalised():
    e = HashEmbedder(dim=128)
    v1, v2 = e.embed_query("Delta Lake on Databricks"), e.embed_query("Delta Lake on Databricks")
    assert v1 == v2
    assert len(v1) == 128
    assert math.isclose(math.sqrt(sum(x * x for x in v1)), 1.0, rel_tol=1e-9)


def test_related_text_scores_higher_than_unrelated():
    e = HashEmbedder()
    query = e.embed_query("wildfire risk for California counties")
    related, unrelated = e.embed_documents(
        ["Scores wildfire risk for California counties daily", "Card payment fraud features"]
    )
    assert _cos(query, related) > _cos(query, unrelated)


def test_empty_text_is_a_zero_vector():
    assert set(HashEmbedder(dim=8).embed_query("")) == {0.0}

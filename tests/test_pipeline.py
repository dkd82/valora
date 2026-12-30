from __future__ import annotations

import numpy as np

from valora import HashingEmbedder, ValueEstimator, ValueSelectionPipeline

TEXTS = [
    "the cat sat on the mat",
    "the dog sat on the mat",
    "the cat sat on the mat",
    "stocks rose sharply today",
    "markets rallied on strong earnings",
    "stocks rose sharply today",
    "the team scored a late goal",
    "the team scored a late goal",
    "the player scored a late goal",
]
LABELS = np.array([0, 0, 0, 1, 1, 1, 2, 2, 2])


def _pipeline(**kw):
    defaults = dict(
        embedder=HashingEmbedder(dim=64),
        estimator=ValueEstimator(k=3),
        budget=0.3,
    )
    defaults.update(kw)
    return ValueSelectionPipeline(**defaults)


def test_pipeline_run_end_to_end():
    res = _pipeline().run(TEXTS, labels=LABELS)
    assert len(res) == res.budget == 3
    assert all(0 <= i < len(TEXTS) for i in res.selected)
    assert len(set(res.selected.tolist())) == 3
    assert res.scores.shape == (len(TEXTS),)


def test_pipeline_with_dedupe_restricts_candidates():
    res = _pipeline(dedupe_threshold=0.99).run(TEXTS, labels=LABELS)
    assert res.deduped is not None
    assert set(res.selected.tolist()) <= set(res.deduped.tolist())


def test_pipeline_is_serializable_and_reproducible():
    p = _pipeline(strategy="facility_location")
    res1 = p.run(TEXTS, labels=LABELS)
    config = p.to_dict()
    p2 = ValueSelectionPipeline.from_dict(config)
    res2 = p2.run(TEXTS, labels=LABELS)
    assert np.array_equal(res1.selected, res2.selected)
    assert config["strategy"] == "facility_location"
    assert config["embedder"]["class"] == "HashingEmbedder"


def test_pipeline_without_labels_uses_representation_only():
    res = _pipeline().run(TEXTS)
    assert len(res) == 3
    assert "representativeness" in res.signals


def test_pipeline_from_dict_uses_dataclass_defaults():
    config = _pipeline().to_dict()
    config.pop("coverage_weight")
    p = ValueSelectionPipeline.from_dict(config)
    assert p.coverage_weight == 2.0


def test_sentence_transformer_device_survives_serialization(monkeypatch):
    """build_embedder used to drop ``device``: a pipeline saved for GPU came back on the default."""
    import sys
    import types

    import numpy as np

    created = []

    class FakeModel:
        def __init__(self, name, device=None):
            created.append((name, device))

        def get_sentence_embedding_dimension(self):
            return 4

        def encode(self, samples, **kwargs):
            return np.ones((len(samples), 4))

    fake = types.ModuleType("sentence_transformers")
    fake.SentenceTransformer = FakeModel
    monkeypatch.setitem(sys.modules, "sentence_transformers", fake)

    from valora import SentenceTransformerEmbedder

    pipeline = ValueSelectionPipeline(
        embedder=SentenceTransformerEmbedder("some-model", device="cuda:0"),
        estimator=ValueEstimator(),
    )
    config = pipeline.to_dict()
    assert config["embedder"]["device"] == "cuda:0"
    rebuilt = ValueSelectionPipeline.from_dict(config)
    assert created == [("some-model", "cuda:0"), ("some-model", "cuda:0")]
    assert rebuilt.embedder.device == "cuda:0"


def test_sentence_transformer_default_device_round_trips_as_none(monkeypatch):
    import sys
    import types

    seen = []

    class FakeModel:
        def __init__(self, name, device=None):
            seen.append(device)

        def get_sentence_embedding_dimension(self):
            return 2

    fake = types.ModuleType("sentence_transformers")
    fake.SentenceTransformer = FakeModel
    monkeypatch.setitem(sys.modules, "sentence_transformers", fake)

    from valora import SentenceTransformerEmbedder, build_embedder
    from valora.pipeline import _embedder_spec

    spec = _embedder_spec(SentenceTransformerEmbedder("m"))
    assert spec["device"] is None
    build_embedder(spec)
    assert seen == [None, None]


def _seed_pool():
    texts = [f"word{i % 7} topic{i % 3} item{i}" for i in range(120)]
    labels = np.array([i % 3 for i in range(120)])
    return texts, labels, np.arange(9)


def test_seed_rows_are_never_selected_again():
    texts, labels, seed = _seed_pool()
    for strategy in ("facility_location", "value", "random"):
        pipeline = _pipeline(budget=30, strategy=strategy, estimator=ValueEstimator(k=5))
        res = pipeline.run(texts, labels=labels, seed_idx=seed, label_coverage="seed_only")
        assert len(res) == 30
        assert not set(res.selected.tolist()) & set(seed.tolist()), strategy


def test_seed_rows_are_excluded_with_dedupe_too():
    texts, labels, seed = _seed_pool()
    pipeline = _pipeline(budget=20, dedupe_threshold=0.99, estimator=ValueEstimator(k=5))
    res = pipeline.run(texts, labels=labels, seed_idx=seed, label_coverage="seed_only")
    assert not set(res.selected.tolist()) & set(seed.tolist())


def test_seed_covering_everything_is_an_error():
    texts, labels, _ = _seed_pool()
    import pytest

    with pytest.raises(ValueError, match="nothing left"):
        _pipeline(budget=5, estimator=ValueEstimator(k=5)).run(
            texts, labels=labels, seed_idx=np.arange(len(texts)), label_coverage="seed_only"
        )


def _fake_st(monkeypatch):
    import sys
    import types

    calls = {"encoded": [], "init": []}

    class FakeModel:
        def __init__(self, name, device=None):
            calls["init"].append(name)

        def get_sentence_embedding_dimension(self):
            return 3

        def encode(self, samples, **kwargs):
            calls["encoded"].append(list(samples))
            return np.ones((len(samples), 3))

    fake = types.ModuleType("sentence_transformers")
    fake.SentenceTransformer = FakeModel
    monkeypatch.setitem(sys.modules, "sentence_transformers", fake)
    return calls


def test_default_model_is_multilingual_and_e5_gets_its_prefix(monkeypatch):
    from valora import DEFAULT_MODEL_NAME, SentenceTransformerEmbedder

    calls = _fake_st(monkeypatch)
    embedder = SentenceTransformerEmbedder()
    assert embedder.model_name == DEFAULT_MODEL_NAME == "intfloat/multilingual-e5-base"
    embedder.embed(["bonjour", "salut"])
    assert calls["encoded"] == [["query: bonjour", "query: salut"]]


def test_prefix_is_empty_for_other_models_and_can_be_overridden(monkeypatch):
    from valora import SentenceTransformerEmbedder

    calls = _fake_st(monkeypatch)
    SentenceTransformerEmbedder("sentence-transformers/all-MiniLM-L6-v2").embed(["a"])
    SentenceTransformerEmbedder("intfloat/multilingual-e5-small", prefix="").embed(["b"])
    SentenceTransformerEmbedder("some/model", prefix="passage: ").embed(["c"])
    assert calls["encoded"] == [["a"], ["b"], ["passage: c"]]


def test_prefix_round_trips_and_old_specs_keep_no_prefix(monkeypatch):
    from valora import SentenceTransformerEmbedder, build_embedder
    from valora.pipeline import _embedder_spec

    calls = _fake_st(monkeypatch)
    spec = _embedder_spec(SentenceTransformerEmbedder())
    assert spec["prefix"] == "query: "
    build_embedder(spec).embed(["x"])
    old_spec = {
        "class": "SentenceTransformerEmbedder",
        "model_name": "intfloat/multilingual-e5-base",
    }
    build_embedder(old_spec).embed(["y"])
    assert calls["encoded"] == [["query: x"], ["y"]]

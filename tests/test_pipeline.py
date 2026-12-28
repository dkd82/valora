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

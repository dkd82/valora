"""One value per default: the same knob must not default differently in different places."""

from __future__ import annotations

import inspect

from valora import ValueEstimator, ValueSelectionPipeline, difficulty, select
from valora.pipeline import ValueSelectionPipeline as Pipeline


def _default(func, name):
    return inspect.signature(func).parameters[name].default


def test_proxy_default_is_the_same_everywhere():
    assert _default(difficulty, "proxy") == "linear"
    assert _default(ValueEstimator.__init__, "proxy") == "linear"
    assert ValueEstimator().proxy == "linear"
    assert ValueSelectionPipeline.from_dict(
        {"embedder": {"class": "HashingEmbedder"}, "estimator": {}}
    ).estimator.proxy == "linear"


def test_coverage_weight_default_is_the_same_everywhere():
    assert _default(select, "coverage_weight") == 2.0
    assert Pipeline.__dataclass_fields__["coverage_weight"].default == 2.0
    pipeline = ValueSelectionPipeline.from_dict(
        {"embedder": {"class": "HashingEmbedder"}, "estimator": {}}
    )
    assert pipeline.coverage_weight == 2.0


def test_dedupe_stays_off_by_default():
    """Measured on tuning data: no gain at 0.95/0.98, a loss at 0.90 (see results_step2)."""
    assert Pipeline.__dataclass_fields__["dedupe_threshold"].default is None

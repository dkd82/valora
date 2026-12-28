# Contributing to valora

valora is Apache-2.0 and grows through its contributors. Contributions of code, benchmarks,
research notes, docs and bug reports are all welcome.

## Setup

```bash
python -m venv .venv
. .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
python -m pytest
```

Optional, for the full sentence-transformer / HF paths:

```bash
pip install -e ".[dev,embed,nlp]"
```

## Workflow

1. Browse issues labelled `ready` and pick one.
2. Comment on the issue to get assigned, so nobody duplicates the work.
3. Fork the repo and work on a branch.
4. Open a pull request; a maintainer reviews it.

## Guidelines

- Keep the core dependency-light: `numpy`, `scikit-learn`, `scipy`. Anything heavier goes behind an
  optional extra.
- Every new building block needs unit tests, and a change to the value score needs a benchmark run
  (`python benchmarks/run_selection.py`) whose numbers you report in the PR.
- Prefer small, composable functions over large classes.
- Format with `ruff` (line length 100).
- Never commit secrets, keys, or large generated artifacts.

## Reporting results

When you change a signal, a weight, or a selection strategy, report:

```
python benchmarks/run_selection.py --n 6000 --budget 0.05 --seeds 5 --out benchmarks/results
```

and paste the results table in the PR description. Negative results are valuable — record them in
`research/` instead of discarding them.

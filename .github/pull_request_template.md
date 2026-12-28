## Summary

What does this pull request change and why?

## Checklist

- [ ] Tests pass locally (`python -m pytest`)
- [ ] Lint passes (`ruff check src tests benchmarks`)
- [ ] New or changed building blocks have unit tests
- [ ] Value-score or selection changes include benchmark results below
- [ ] No secrets, keys, or large generated artifacts are committed

## Benchmark results (if applicable)

```
python benchmarks/run_selection.py --n 6000 --budget 0.05 --seeds 5
```

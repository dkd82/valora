# valora research

The open lab for valora. Every step of the data-centric lifecycle hides inefficiencies that
embedding-based value estimation could solve. This folder gathers the ideas, questions, plans and
results so that the strongest ones can graduate into the library.

## Layout

```
research/
  notes/      findings and experiment results (one note per question)
  plans/      concrete research plans in progress
  ideas/      open questions, papers, half-formed ideas
```

## Current themes

- **Signal quality vs. proxy quality** — how does the reliability of the cheap proxy change which
  selection strategy wins? (see `notes/0001-signal-quality-and-coverage.md`)
- **Weight adaptivity** — can the value/coverage trade-off be set from the data instead of a fixed
  hyper-parameter?
- **Beyond selection** — contamination detection and agent-trajectory curation as future building
  blocks on the same primitive.

## Contributing a note

Copy the structure of an existing note: question, setup, results table, interpretation, next
steps. Negative results are first-class — record them.

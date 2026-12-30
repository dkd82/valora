"""The README quickstart must run as written (10 lines, no download) and select what it claims."""

import re
from pathlib import Path

README = Path(__file__).resolve().parents[1] / "README.md"


def _quickstart_code() -> str:
    text = README.read_text(encoding="utf-8")
    section = text.split("## Quickstart", 1)[1].split("\n## ", 1)[0]
    blocks = re.findall(r"```python\n(.*?)```", section, flags=re.S)
    assert blocks, "no python block in the Quickstart section"
    return blocks[0]


def test_quickstart_is_at_most_ten_code_lines():
    lines = [ln for ln in _quickstart_code().splitlines() if ln.strip()]
    assert len(lines) <= 10, len(lines)


def test_quickstart_runs_and_selects_five_percent():
    namespace: dict = {}
    exec(compile(_quickstart_code(), "README quickstart", "exec"), namespace)  # noqa: S102
    result = namespace["result"]
    texts = namespace["texts"]
    chosen = [texts[i] for i in result.selected]
    assert len(chosen) == 20  # 5 % of 400
    assert not set(result.selected) & set(namespace["seed_idx"])
    assert len(set(chosen)) == len(chosen)

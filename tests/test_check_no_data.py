import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "check_no_data", Path(__file__).resolve().parents[1] / "scripts" / "check_no_data.py"
)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)


def test_flags_data_files_and_big_files():
    sizes = {"a/data/x.txt": 10, "b/t.parquet": 10, "c/big.bin": 2_000_000, "d/ok.py": 100}
    bad = mod.problems(list(sizes), size=sizes.__getitem__)
    assert len(bad) == 3
    assert not any(line.startswith("d/ok.py") for line in bad)


def test_accepts_small_source_files():
    assert mod.problems(["src/x.py", "docs/a.md"], size=lambda p: 500) == []

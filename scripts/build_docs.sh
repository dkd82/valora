#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT="${1:-$ROOT/docs}"

cd "$ROOT"
PYTHONPATH=src pdoc -o "$OUT" \
  valora \
  valora.embed \
  valora.signals \
  valora.value \
  valora.select \
  valora.dedupe \
  valora.pipeline

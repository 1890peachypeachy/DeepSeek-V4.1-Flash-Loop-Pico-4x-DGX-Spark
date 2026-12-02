#!/usr/bin/env bash
# Download Jason Titus's R5-A@300 looped-reasoning adapter and pack it into FP32 r5a_loop.bin
# for Pico v2 (dsgb10_rank). Copies only need the packed .bin at the same path on all 4 Sparks.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
ADAPTER_URL="${ADAPTER_URL:-https://github.com/jasontitus/dsv41-loop-eval/releases/latest/download/dsv41-loop-adapter-r5a-000300.tar.gz}"
STAGE_DIR="${STAGE_DIR:-/var/tmp/dsv41-loop/download}"
OUT_BIN="${OUT_BIN:-/var/tmp/dsv41-loop/r5a_loop.bin}"
PYTHON_BIN="${PYTHON_BIN:-python3}"

mkdir -p "$STAGE_DIR" "$(dirname "$OUT_BIN")"
echo "Downloading R5-A@300 adapter from $ADAPTER_URL ..."
curl -fL "$ADAPTER_URL" | tar xz -C "$STAGE_DIR"

ADAPTER_DIR="$STAGE_DIR/adapters/r5a-000300"
if [ ! -f "$ADAPTER_DIR/loop.json" ]; then
  echo "ERROR: Expected $ADAPTER_DIR/loop.json after unpacking" >&2
  exit 1
fi

echo "Packing $ADAPTER_DIR -> $OUT_BIN ..."
"$PYTHON_BIN" "$ROOT/tools/pack_loop_adapter.py" --adapter "$ADAPTER_DIR" --out "$OUT_BIN"
echo "Done: $OUT_BIN (copy this file to the exact same path on all 4 Sparks)"

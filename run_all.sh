#!/usr/bin/env bash
set -euo pipefail

DATA_DIR="${1:-/content/data/processed_legal_qa}"
WORK_DIR="${2:-/content/legal_qa_work}"
OUTPUT="${3:-/content/submission.json}"

python pipeline.py embed --data "$DATA_DIR" --work "$WORK_DIR"
python pipeline.py retrieve --data "$DATA_DIR" --work "$WORK_DIR"
python pipeline.py rerank --data "$DATA_DIR" --work "$WORK_DIR"
python pipeline.py generate --data "$DATA_DIR" --work "$WORK_DIR"
python pipeline.py export --data "$DATA_DIR" --work "$WORK_DIR" --output "$OUTPUT"


#!/usr/bin/env bash
# Download the Zalo AI 2021 Legal Text Retrieval dataset (GreenNode/zalo-ai-legal-text-retrieval-vn,
# MIT license) from Hugging Face into data/raw/, using the file names the loader expects:
#   data/raw/corpus.jsonl, queries.jsonl, qrels_test.jsonl, qrels_train.jsonl
# The revision is pinned so the corpus matches the one used for the results in reports/.
# Override with: REVISION=main scripts/download_data.sh
set -euo pipefail
cd "$(dirname "$0")/.."

REPO="GreenNode/zalo-ai-legal-text-retrieval-vn"
REVISION="${REVISION:-12d76d4d04b94ceada970fcfbe7fec20bfa97389}"
BASE="https://huggingface.co/datasets/${REPO}/resolve/${REVISION}"
OUT="data/raw"
mkdir -p "$OUT"

fetch() {  # fetch <path in dataset repo> <local file name>
  if [ -s "$OUT/$2" ]; then echo "skip $OUT/$2 (exists)"; return; fi
  echo "get  $1 -> $OUT/$2"
  curl -fL --retry 3 -o "$OUT/$2.part" "$BASE/$1"
  mv "$OUT/$2.part" "$OUT/$2"
}

fetch corpus.jsonl corpus.jsonl            # ~115 MB, 61,425 articles
fetch queries.jsonl queries.jsonl
fetch qrels/test.jsonl qrels_test.jsonl    # 788 test questions
fetch qrels/train.jsonl qrels_train.jsonl

wc -l "$OUT"/*.jsonl

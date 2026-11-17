#!/usr/bin/env bash
cd "$(dirname "$0")/.."; unset VIRTUAL_ENV
for i in 1 2; do uv run legal-rag bench --pipelines P6_hyde --subset 150 --workers 4 >> reports/logs/hyde_v2.log 2>&1; done
for i in 1 2; do uv run legal-rag bench --pipelines P6_hyde --workers 4 >> reports/logs/hyde_v2.log 2>&1; done
uv run legal-rag report > /dev/null 2>&1; uv run legal-rag analyze > /dev/null 2>&1
echo "=== $(date '+%H:%M:%S') HYDE V2 XONG" >> reports/logs/overnight.log

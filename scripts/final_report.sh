#!/usr/bin/env bash
# Chờ script qua đêm, thí nghiệm chunking và GraphRAG xong rồi viết báo cáo cuối.
cd "$(dirname "$0")/.."; unset VIRTUAL_ENV
until grep -q "XONG" reports/logs/overnight.log && ! pgrep -f "legal-rag chunk-ablation" >/dev/null \
      && ! pgrep -f "run_graph.sh" >/dev/null; do sleep 60; done
uv run legal-rag report > reports/logs/report.out 2>&1
uv run legal-rag analyze > /dev/null 2>&1
echo "=== $(date '+%H:%M:%S') BÁO CÁO CUỐI XONG" >> reports/logs/overnight.log

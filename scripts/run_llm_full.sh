#!/usr/bin/env bash
# Mở rộng P7–P9 ra đủ 788 câu (bỏ qua câu đã có), mỗi pipeline 2 lượt để bù câu lỗi.
cd "$(dirname "$0")/.."; unset VIRTUAL_ENV
for p in P8_corrective P7_multi_query P9_agentic; do
  for i in 1 2; do uv run legal-rag bench --pipelines $p --workers 4 >> reports/logs/llm_full.log 2>&1; done
done
uv run legal-rag report > /dev/null 2>&1; uv run legal-rag analyze > /dev/null 2>&1
echo "=== $(date '+%H:%M:%S') P7-P9 788 XONG" >> reports/logs/overnight.log

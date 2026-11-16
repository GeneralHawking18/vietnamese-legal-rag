#!/usr/bin/env bash
# Chạy toàn bộ thí nghiệm qua đêm. Mỗi bước chạy tiếp được nếu bị ngắt.
set -u
cd "$(dirname "$0")/.."
unset VIRTUAL_ENV
LOG=reports/logs; mkdir -p "$LOG"
step() { echo "=== $(date '+%H:%M:%S') $*" | tee -a "$LOG/overnight.log"; }

step "chờ ingest xong"
while pgrep -f "legal-rag ingest" >/dev/null; do sleep 30; done
grep -q "{'chunks'" "$LOG/ingest.log" || { step "ingest chưa xong/thất bại — chạy lại ingest"; uv run legal-rag ingest >> "$LOG/ingest.log" 2>&1; }

step "1. truy hồi P1–P5 trên 788 câu"
for i in 1 2; do uv run legal-rag bench --pipelines P1_bm25,P2_dense,P3_hybrid,P4_hybrid_rerank,P5_parent_child >> "$LOG/bench.log" 2>&1; done
step "2. truy hồi P6–P9 trên tập con 150"
for i in 1 2; do uv run legal-rag bench --pipelines P6_hyde,P7_multi_query,P8_corrective,P9_agentic --subset 150 --workers 4 >> "$LOG/bench.log" 2>&1; done
uv run legal-rag report > /dev/null 2>&1
step "3. đánh giá câu trả lời 50 câu × 4 pipeline (RAGAS)"
for i in 1 2; do uv run legal-rag answer-eval --workers 4 >> "$LOG/answers.log" 2>&1; done
uv run legal-rag report > /dev/null 2>&1
step "4. mở rộng P6–P9 ra đủ 788 câu (nếu còn thời gian)"
for i in 1 2; do uv run legal-rag bench --pipelines P6_hyde,P7_multi_query,P8_corrective,P9_agentic --workers 4 >> "$LOG/bench.log" 2>&1; done
step "5. báo cáo cuối"
uv run legal-rag report > "$LOG/report.out" 2>&1
step "XONG"

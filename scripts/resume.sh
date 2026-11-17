#!/usr/bin/env bash
# Chạy tiếp các phần còn dở: P10 GraphRAG, thí nghiệm chunking, rồi báo cáo cuối. Mọi bước tự bỏ qua phần đã xong.
cd "$(dirname "$0")/.."; unset VIRTUAL_ENV
docker compose up -d
until docker compose exec -T db pg_isready -U legal >/dev/null 2>&1; do sleep 2; done
nohup caffeinate -i scripts/run_graph.sh >/dev/null 2>&1 &
nohup caffeinate -i uv run legal-rag chunk-ablation >> reports/logs/ablation.log 2>&1 &
sleep 5
nohup scripts/final_report.sh >/dev/null 2>&1 &
echo "Đã chạy tiếp. Xem tiến độ: tail -3 reports/logs/overnight.log"

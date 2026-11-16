#!/usr/bin/env bash
# Chạy P10 GraphRAG trên đủ 788 câu (2 lượt để bù câu lỗi).
cd "$(dirname "$0")/.."; unset VIRTUAL_ENV
for i in 1 2; do uv run legal-rag bench --pipelines P10_graph >> reports/logs/graph.log 2>&1; done

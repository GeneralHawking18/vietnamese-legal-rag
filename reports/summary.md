# Kết quả so sánh RAG — Zalo Legal 2021 (test)
LLM: `claude_cli:haiku` · embed `BAAI/bge-m3` · rerank `BAAI/bge-reranker-v2-m3`

## Truy hồi — toàn bộ 788 câu test (chỉ pipeline đã chạy đủ)
| pipeline | n | Hit@1 | Hit@5 | Hit@10 | MRR@10 | nDCG@10 | Recall@5 | p50_ms | p95_ms | LLM/câu |
|---|---|---|---|---|---|---|---|---|---|---|
| P1_bm25 | 788 | 0.5292 | 0.8109 | 0.8668 | 0.6488 | 0.7017 | 0.8096 | 1 | 2 | 0 |
| P2_dense | 788 | 0.6053 | 0.8629 | 0.9277 | 0.715 | 0.7661 | 0.8617 | 44 | 99 | 0 |
| P3_hybrid | 788 | 0.5888 | 0.882 | 0.9327 | 0.717 | 0.7694 | 0.8807 | 43 | 52 | 0 |
| P4_hybrid_rerank | 788 | 0.7094 | 0.9454 | **0.9734** | 0.8133 | 0.8521 | 0.9435 | 2603 | 3113 | 0 |
| P5_parent_child | 788 | **0.7259** | **0.948** | 0.967 | **0.824** | **0.8589** | **0.9461** | 1289 | 1482 | 0 |

## Truy hồi — tập con 150 câu (seed 42), so được mọi pipeline (cột n = số câu đã có kết quả)
| pipeline | n | Hit@1 | Hit@5 | Hit@10 | MRR@10 | nDCG@10 | Recall@5 | p50_ms | p95_ms | LLM/câu |
|---|---|---|---|---|---|---|---|---|---|---|
| P1_bm25 | 150 | 0.5933 | 0.8667 | 0.9067 | 0.7178 | 0.7648 | 0.8667 | 1 | 2 | 0 |
| P2_dense | 150 | 0.6333 | 0.88 | 0.96 | 0.7432 | 0.7956 | 0.88 | 43 | 83 | 0 |
| P3_hybrid | 150 | 0.6533 | 0.92 | 0.98 | 0.7739 | 0.8246 | 0.92 | 42 | 52 | 0 |
| P4_hybrid_rerank | 150 | 0.7333 | 0.98 | **1.0** | 0.841 | 0.8808 | 0.98 | 2625 | 3137 | 0 |
| P5_parent_child | 150 | 0.7533 | **0.9867** | 0.9867 | 0.8494 | 0.884 | **0.9867** | 1310 | 1524 | 0 |
| P6_hyde | 150 | 0.7333 | 0.9733 | 0.98 | 0.837 | 0.8732 | 0.9733 | 12314 | 15012 | 1 |
| P7_multi_query | 150 | 0.7467 | 0.9733 | 0.9933 | 0.8484 | 0.8849 | 0.9733 | 22116 | 24734 | 1 |
| P8_corrective | 150 | **0.82** | 0.98 | **1.0** | **0.8943** | **0.9209** | 0.98 | 21290 | 25128 | 1 |
| P9_agentic | 150 | 0.7333 | 0.9667 | 0.98 | 0.8362 | 0.8725 | 0.9667 | 20912 | 25737 | 1 |

## Kiểm định chênh lệch MRR@10 (paired bootstrap 10.000 lần, seed 42)
Toàn bộ 788 câu:

| so sánh | n | ΔMRR@10 | CI95 | p | kết luận |
|---|---|---|---|---|---|
| P1_bm25 → P2_dense | 788 | 0.0662 | [+0.037, +0.095] | 0.0 | khác biệt có ý nghĩa |
| P2_dense → P3_hybrid | 788 | 0.0019 | [-0.020, +0.024] | 0.8626 | chưa đủ bằng chứng |
| P3_hybrid → P4_hybrid_rerank | 788 | 0.0963 | [+0.077, +0.117] | 0.0 | khác biệt có ý nghĩa |
| P4_hybrid_rerank → P5_parent_child | 788 | 0.0107 | [-0.002, +0.024] | 0.1062 | chưa đủ bằng chứng |
| P2_dense → P6_hyde | 150 | 0.0938 | [+0.045, +0.142] | 0.0 | khác biệt có ý nghĩa |
| P4_hybrid_rerank → P7_multi_query | 150 | 0.0075 | [-0.001, +0.019] | 0.1078 | chưa đủ bằng chứng |
| P4_hybrid_rerank → P8_corrective | 150 | 0.0533 | [+0.028, +0.082] | 0.0 | khác biệt có ý nghĩa |
| P4_hybrid_rerank → P9_agentic | 150 | -0.0047 | [-0.023, +0.009] | 0.595 | chưa đủ bằng chứng |

Tập con 150 câu (so các pipeline gọi LLM với P4):

| so sánh | n | ΔMRR@10 | CI95 | p | kết luận |
|---|---|---|---|---|---|
| P4_hybrid_rerank → P5_parent_child | 150 | 0.0085 | [-0.018, +0.035] | 0.5232 | chưa đủ bằng chứng |
| P4_hybrid_rerank → P6_hyde | 150 | -0.004 | [-0.027, +0.015] | 0.7628 | chưa đủ bằng chứng |
| P4_hybrid_rerank → P7_multi_query | 150 | 0.0075 | [-0.001, +0.019] | 0.1078 | chưa đủ bằng chứng |
| P4_hybrid_rerank → P8_corrective | 150 | 0.0533 | [+0.028, +0.082] | 0.0 | khác biệt có ý nghĩa |
| P4_hybrid_rerank → P9_agentic | 150 | -0.0047 | [-0.023, +0.009] | 0.595 | chưa đủ bằng chứng |

## Thí nghiệm chunking (788 câu) — cấu trúc điều→khoản (P3/P4) vs nguyên điều vs cửa sổ 256 từ
| pipeline | n | Hit@1 | Hit@5 | Hit@10 | MRR@10 | nDCG@10 | Recall@5 | p50_ms | p95_ms | LLM/câu |
|---|---|---|---|---|---|---|---|---|---|---|
| P3_hybrid | 788 | 0.5888 | 0.882 | 0.9327 | 0.717 | 0.7694 | 0.8807 | 43 | 52 | 0 |
| P4_hybrid_rerank | 788 | **0.7094** | **0.9454** | **0.9734** | **0.8133** | **0.8521** | **0.9435** | 2603 | 3113 | 0 |

## Câu trả lời — 50 câu đầu của tập con
| pipeline | n | n_ragas | faithfulness | answer_relevancy | gold_in_context | gold_cited | refusal_rate | citations_dropped/câu | LLM/câu | p50_ms |
|---|---|---|---|---|---|---|---|---|---|---|
| P2_dense | 50 | 33 | 0.8461 | 0.8333 | 0.88 | 0.72 | 0.34 | 0.0 | 1 | 6940 |
| P4_hybrid_rerank | 50 | 36 | 0.8482 | 0.8423 | **1.0** | 0.84 | 0.28 | 0.0 | 1 | 15306 |
| P7_multi_query | 50 | 35 | 0.8482 | **0.8424** | **1.0** | 0.8 | 0.3 | 0.0 | 2 | 18200 |
| P8_corrective | 50 | 36 | **0.8545** | 0.8112 | **1.0** | **0.86** | 0.28 | 0.0 | 2 | 18082 |

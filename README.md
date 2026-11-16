# Chatbot pháp luật Việt Nam — so sánh 9 phương pháp RAG

Chatbot hỏi đáp pháp luật (FastAPI) + phòng thí nghiệm so sánh phương pháp RAG trên bộ **Zalo AI 2021 Legal Text Retrieval** (61.425 điều luật, 788 câu hỏi test có nhãn điều luật đúng).

- Thiết kế: `docs/superpowers/specs/2026-11-16-vn-legal-rag-design.md`
- Kế hoạch: `docs/superpowers/plans/2026-11-16-vn-legal-rag.md`
- Kết quả: `reports/summary.md` (+ CSV), chấm tay: `reports/manual_review.csv`

## Pipeline

| Tên | Ý tưởng |
|---|---|
| P1_bm25 | BM25, tách từ pyvi |
| P2_dense | bge-m3 dense trên pgvector (HNSW cosine) |
| P3_hybrid | BM25 + dense, RRF k=60 |
| P4_hybrid_rerank | P3 + bge-reranker-v2-m3 (50 → 30) |
| P5_parent_child | Tìm trên chunk con 128 từ, trả điều cha |
| P6_hyde | LLM viết đoạn luật giả định → dense → rerank |
| P7_multi_query | RAG-Fusion: câu gốc + 3 biến thể → RRF → rerank |
| P8_corrective | P4 → LLM chấm top-5 → viết lại & tìm lại nếu không liên quan |
| P9_agentic | LLM chọn công cụ (bm25/dense/hybrid) + truy vấn, thử lại nếu điểm thấp |

LLM mặc định: Claude Haiku qua `claude -p` (đổi bằng `LLM_PROVIDER=gemini|ollama` trong `.env`). Mọi lời gọi LLM được cache ở `artifacts/llm_cache.sqlite`.

## Chạy

```bash
cp .env.example .env
docker compose up -d
uv sync
uv run legal-rag ingest                      # ~1–2 giờ trên M1 Max (chạy tiếp được)
uv run legal-rag bench --pipelines P1_bm25,P4_hybrid_rerank          # 788 câu test
uv run legal-rag bench --pipelines P6_hyde --subset 150 --workers 4  # tập con cố định seed 42
uv run legal-rag answer-eval                 # 50 câu × 4 pipeline, RAGAS + chỉ số trích dẫn
uv run legal-rag report                      # reports/summary.md
uv run legal-rag ask "Công an xã có được phạt lỗi không mang bằng lái không?"
uv run uvicorn src.main:app --reload         # POST /chat, GET /pipelines, /docs
uv run pytest                                # unit test; thêm -m integration cho test Postgres
```

Chạy cả bộ qua đêm: `nohup caffeinate -i scripts/run_overnight.sh &` (log ở `reports/logs/`).

## Cách đo

- **Truy hồi** (nhãn Zalo, mức điều luật): Hit@1/5/10, MRR@10, nDCG@10, Recall@5, độ trễ p50/p95, số lượt LLM/câu. Hầu hết câu chỉ có 1 điều đúng nên MRR@10 và Hit@K là chỉ số chính.
- **Câu trả lời**: RAGAS 0.4.4 faithfulness + answer relevancy (giám khảo = cùng LLM, embedding bge-m3), tỉ lệ điều đúng nằm trong context / được trích dẫn, tỉ lệ từ chối, số trích dẫn bị loại vì ngoài context.
- Câu nào gọi LLM lỗi thì **không ghi** (để lần chạy sau làm lại), tránh lẫn kết quả "fallback" vào số liệu.

## Giới hạn đã biết

- `claude -p` không chỉnh được temperature; kết quả lặp lại được nhờ cache, không nhờ temperature 0.
- RAGAS dùng prompt tiếng Anh trên câu trả lời tiếng Việt và cùng model với bộ sinh → cần đối chiếu với 30 câu chấm tay (`manual_review.csv`) trước khi tin.
- Điểm RAGAS chỉ tính trên câu không bị từ chối (cột `n_ragas`); pipeline từ chối nhiều có thể được điểm faithfulness cao hơn thực tế.
- P5 trả chunk con; điều rất dài có thể chiếm nhiều chỗ trong top 30 nên đôi khi ít hơn 10 điều khác nhau → Hit@10/nDCG@10 của P5 hơi thiệt.
- Dữ liệu là văn bản đến ~2021; chatbot luôn kèm câu miễn trừ "không phải tư vấn pháp lý".

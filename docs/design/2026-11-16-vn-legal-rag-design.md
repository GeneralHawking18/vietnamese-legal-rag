# Thiết kế: Chatbot pháp luật tiếng Việt + phòng thí nghiệm so sánh phương pháp RAG

Ngày: 2026-11-16 · Tài liệu thiết kế ban đầu (viết trước khi triển khai; kết quả thực tế xem `reports/summary.md`).

## 1. Mục đích và lý do

Mục đích: **làm một project thật**: kéo dữ liệu pháp luật thật về, dựng một chatbot pháp luật tiếng Việt, và **cài đặt nhiều phương pháp RAG rồi đo xem phương pháp nào thật sự tốt hơn, tốt hơn bao nhiêu, đổi lại tốn gì** (độ trễ, số lượt gọi LLM).

Mục tiêu chính là **thử nghiệm và hiểu**, có số đo thật (chỉ báo số sau khi đã chạy thật).

## 2. Mục tiêu / Không làm / Thất bại nếu

**Mục tiêu**
- Một chatbot hỏi đáp pháp luật tiếng Việt qua HTTP API, trả lời có trích dẫn điều luật, chọn được phương pháp RAG theo tên.
- Một lệnh benchmark chạy các phương pháp trên cùng dữ liệu, cùng LLM, cùng prompt, cùng K, và xuất bảng so sánh (Markdown + CSV/JSON).
- Code theo AI Feature-based Clean Architecture (skill `coding-skills:ai-clean-arch`).

**Không làm (giai đoạn 1)**
- Không giao diện web (chỉ API + Swagger của FastAPI; có thể thêm UI sau).
- Không đăng nhập, không lưu lịch sử hội thoại nhiều lượt (mỗi câu hỏi độc lập).
- Không fine-tune model.
- Không OCR (dữ liệu Zalo đã là văn bản sạch). OCR có thể là giai đoạn sau.
- GraphRAG: để giai đoạn 2, và chỉ trên một tập con văn bản.

**Thất bại nếu (dù code chạy)**
- So sánh không công bằng: các phương pháp khác nhau ở nhiều chỗ cùng lúc (chunk khác, prompt khác, K khác) nên không biết khác biệt đến từ đâu.
- Con số không lặp lại được (không cố định seed, tập con, phiên bản model, cache).
- Hết quota Gemini giữa chừng làm mất kết quả đã chạy.
- Chatbot bịa điều luật không có trong kho.

## 3. Ràng buộc

- **Máy**: Apple M1 Max, 64GB RAM. Có Docker, `uv`, Ollama.
- **LLM** (quyết định cập nhật 16/11, người dùng chọn): mặc định **Claude Haiku 5.5 gọi qua Claude Code CLI local** (`claude -p --model haiku`, không công cụ, không session) — provider `claude_cli`. Phương án thay thế qua cấu hình: Google Gemini Flash Lite (key miễn phí người dùng đã có, `GEMINI_API_KEY` trong `.env`, ~500 request/ngày) — provider `gemini`; và Ollama — provider `ollama`. Không ghi key vào code hay log. Tên model là cấu hình (`LLM_PROVIDER`, `LLM_MODEL`).
- **Yêu cầu thời gian**: người dùng muốn nhận kết quả benchmark vào sáng 17/11 → triển khai ngay, chạy benchmark qua đêm.
- **Embedding và reranker chạy local** (không tốn quota): `BAAI/bge-m3` (dense) và `BAAI/bge-reranker-v2-m3`, chạy trên MPS/CPU.
- **Kho vector**: PostgreSQL + pgvector qua Docker Compose (người dùng đã dùng pgvector trước đây).
- **Quy chuẩn code** theo skill ai-clean-arch: `uv`; `dependency-injector`; Loguru qua `from src.core.logging import logger`; UseCase là `@dataclass` thin orchestrator, không `_private_method`; typed domain exceptions; docstring Google bằng tiếng Việt; file trong `ai/rag/` có tiền tố thư viện (`custom_`, `bm25s_`, `flagembedding_`, `pgvector_`, `gemini_`…); interface ở `domain/interfaces/`; ba loại test (domain, usecase với mock, integration có marker). Ví dụ MongoDB trong skill chỉ minh hoạ — project này dùng Postgres.

## 4. Dữ liệu (đã kiểm tra thực tế)

Nguồn: Hugging Face `GreenNode/zalo-ai-legal-text-retrieval-vn` (MIT, không gated). File: `corpus.jsonl`, `queries.jsonl`, `qrels/train.jsonl`, `qrels/test.jsonl`.

- Corpus: **61.425 điều luật** từ 3.271 văn bản. `_id` dạng `"01/2009/tt-bnn+1"` (số hiệu văn bản + số điều), có `title` ("Điều 1. Phạm vi áp dụng") và `text`.
- Queries: 3.298 câu; **test: 788 câu**, train: 2.432 câu. Mọi câu đều có nhãn.
- Nhãn: test có 783 câu 1 điều đúng, 5 câu 2 điều đúng → **MRR@10, nDCG@10, Hit@K** là chỉ số chính; Recall@K ≈ Hit@K.
- Độ dài `text`: trung vị ~183 từ, p90 ~592, p99 ~1.666, max ~55.000 từ; **~8.000 điều > 512 từ** → chunking quan trọng với các điều dài (reranker giới hạn ~512 token).
- Văn bản **chưa tách từ** → BM25 cần tách từ tiếng Việt (`pyvi`).
- Không có câu trả lời mẫu (chỉ có điều luật đúng) → không đo "answer correctness" theo đáp án; đo câu trả lời bằng faithfulness / answer relevancy và chấm tay.
- Lưu ý pháp lý: kho là văn bản tới ~2021, có thể đã bị sửa đổi. Chatbot phải ghi rõ "thông tin tham khảo, không phải tư vấn pháp lý; dữ liệu tới năm 2021".

## 5. Các hướng đã cân nhắc (Approaches)

1. **Tự viết khung, dùng thư viện cho từng bộ phận** — *đã chọn*. Mỗi phương pháp RAG là một pipeline cấu hình được, lắp từ các bộ phận dùng chung. Hiểu từng bước, so công bằng, hợp clean architecture. Đổi lại phải tự code HyDE, multi-query, CRAG…
2. **LlamaIndex / LangChain** — nhanh, nhiều thứ có sẵn, nhưng mặc định ẩn (prompt, chunk) khác nhau giữa module làm so sánh lệch, và khó giải thích khác biệt. Loại.
3. **Như (1) nhưng chấm câu trả lời bằng RAGAS** — người dùng muốn dùng RAGAS → **gộp vào (1)**: RAGAS chỉ dùng cho tầng câu trả lời, kèm ~30 câu chấm tay để kiểm tra RAGAS có khớp người chấm trên tiếng Việt không. Tầng truy hồi chấm bằng nhãn Zalo, không dùng RAGAS.

Kiến trúc: **một lõi, hai cửa vào** — FastAPI chat endpoint và CLI benchmark, cùng gọi một use case "trả lời/truy hồi bằng pipeline X".

## 6. Danh sách phương pháp (ablation: mỗi lần đổi một bước)

| Mã | Phương pháp | Truy hồi | Gọi LLM khi truy hồi |
|---|---|---|---|
| P1 | BM25 (pyvi tách từ) | sparse | 0 |
| P2 | Dense bge-m3 | dense | 0 |
| P3 | Hybrid BM25 + dense, gộp bằng RRF (k=60) | hybrid | 0 |
| P4 | P3 + rerank bge-reranker-v2-m3 (top-50 → top-K) | hybrid + rerank | 0 |
| P5 | P4 nhưng chunk con + trả về điều cha (parent–child) | hybrid + rerank | 0 |
| P6 | HyDE: LLM viết đoạn luật giả định → dense search | dense | 1 |
| P7 | Multi-query / RAG-Fusion: LLM sinh 3 biến thể → RRF | hybrid | 1 |
| P8 | Corrective RAG: P4 → LLM chấm độ liên quan → nếu kém thì viết lại câu hỏi và tìm lại | hybrid + rerank | 1–2 |
| P9 | Agentic router: LLM chọn công cụ (BM25 theo số hiệu/từ khoá, dense, hybrid) và có thể tìm lại 1 lần | tuỳ | 1–3 |
| P10 (giai đoạn 2) | GraphRAG trên tập con | graph | nhiều |

Thêm thí nghiệm phụ về **chunking** (chạy với P3/P4): nguyên điều / cắt cố định 256 & 512 token có overlap / cắt theo khoản ("1.", "2."…).

Chunking mặc định (dùng chung cho P1–P4, P6–P9): **nguyên điều nếu ≤ ~400 từ, điều dài cắt theo khoản**, mọi chunk mang `article_id` để quy về điều khi chấm. Chấm truy hồi ở **mức điều luật** (gộp chunk cùng điều, lấy hạng cao nhất).

Cố định cho mọi pipeline: K cuối = 5 điều đưa vào context; top-50 ứng viên trước rerank; cùng một prompt sinh câu trả lời; cùng model LLM; temperature 0.

## 7. Ngân sách lượt gọi LLM

Với provider `claude_cli` không có trần 500/ngày nhưng mỗi lượt ~3 giây và tốn hạn mức gói Claude của người dùng, nên vẫn giữ tập con và cache dưới đây. Với `gemini` thì áp đúng trần ~500/ngày.


- P1–P5 không tốn quota → chạy **đủ 788 câu test**.
- P6–P9 tốn quota → chạy trên **tập con cố định 150 câu** (chọn ngẫu nhiên với seed cố định, lưu danh sách id vào file). Ước tính: P6 150 + P7 150 + P8 ~250 + P9 ~300 ≈ 850 lượt ≈ 2 ngày. P1–P5 cũng được báo cáo trên đúng tập con này để so trực tiếp.
- Đánh giá câu trả lời: 50 câu × 4 pipeline đại diện (P2, P4, P7, P8) = 200 lượt sinh + RAGAS (faithfulness, answer relevancy) ~3 lượt/mẫu ≈ 600 → ≈ 800 lượt ≈ 2 ngày.
- **Bắt buộc**:
  - Cache đĩa mọi lời gọi LLM (khoá = hash của model + prompt + tham số), chạy lại không tốn quota.
  - Benchmark chạy tiếp được (resumable): kết quả từng câu ghi ra ngay (JSONL), lần sau bỏ qua câu đã có.
  - Bộ đếm quota theo ngày + giới hạn tốc độ theo phút; khi gần chạm ngưỡng thì dừng sạch, báo "chạy tiếp ngày mai".
  - Có thể đổi sang Ollama (model local) qua cấu hình mà không sửa code (cùng interface LLM).

## 8. Đánh giá

**Tầng truy hồi** (tự động, theo nhãn Zalo): Hit@1/5/10, MRR@10, nDCG@10, Recall@5; kèm độ trễ p50/p95 mỗi câu và số lượt LLM mỗi câu.

**Tầng câu trả lời**: RAGAS (ghim phiên bản) — faithfulness và answer relevancy, LLM giám khảo là Gemini Flash Lite, embedding dùng bge-m3 local. Thêm chỉ số tự viết: **citation validity** (các `article_id` trích dẫn có nằm trong context được đưa vào không) và **tỉ lệ từ chối đúng**.

**Kiểm tra RAGAS**: 30 câu, người dùng tự chấm (thang 0/1 cho "bám căn cứ" và "trả lời đúng ý"), tính độ tương quan với điểm RAGAS. Chỉ tin RAGAS nếu khớp.

**Đầu ra**: `reports/<run_id>/` gồm `summary.md` (bảng so sánh), `per_query.jsonl`, `config.json` (pipeline, model, seed, phiên bản thư viện).

## 9. Hành vi chatbot

- `POST /chat` với `{question, pipeline="P4"}` → `{answer, citations:[{article_id, title, quote}], pipeline, latency_ms, refused}`.
- Trả lời bằng tiếng Việt, mọi khẳng định phải dẫn `article_id`; câu trả lời là JSON có kiểm tra (Pydantic), trích dẫn không có trong context → thử lại 1 lần → vẫn sai thì loại trích dẫn đó.
- Không đủ căn cứ (điểm rerank thấp hơn ngưỡng, hoặc LLM báo không tìm thấy) → từ chối, gợi ý hỏi cụ thể hơn.
- Luôn kèm câu miễn trừ: thông tin tham khảo, không phải tư vấn pháp lý, dữ liệu tới 2021.
- `GET /pipelines` liệt kê pipeline có sẵn.

## 10. Kiến trúc mã (theo ai-clean-arch)

Hai feature:
- `features/legal_qa/` — lõi: entities (`LegalArticle`, `Chunk`, `RetrievedChunk`, `Answer`, `Citation`), interfaces (`IChunker`, `IEmbedder`, `IVectorStore`, `ISparseRetriever`, `IReranker`, `IQueryTransformer`, `ILLMProvider`, `IArticleRepository`, `IPipelineRegistry`), use cases (`IngestCorpusUseCase`, `RetrieveUseCase`, `AnswerQuestionUseCase`), presentation (FastAPI router, DI container), `ai/rag/` (hiện thực các bộ phận và các pipeline P1–P9).
- `features/evaluation/` — use cases `RunRetrievalBenchmarkUseCase`, `RunAnswerEvalUseCase`; interfaces `IMetricCalculator`, `IAnswerJudge` (RAGAS), `IResultStore`; presentation là CLI (Typer).

Pipeline là chiến lược lắp ghép: một service ở tầng `ai/rag/pipelines/` nhận các interface và một cấu hình; use case chỉ chọn pipeline theo tên qua `IPipelineRegistry` rồi gọi. Logic ghép nối không nằm trong use case.

Lưu trữ: Postgres bảng `articles`, `chunks` (vector 1024 chiều, HNSW cosine); BM25 index `bm25s` lưu file trong `artifacts/`. Cache LLM và kết quả benchmark ở `artifacts/` / `reports/` (đều .gitignore trừ reports tóm tắt).

## 11. Để builder tự quyết

- Cấu trúc file chi tiết bên trong các layer, tên lớp cụ thể ngoài các interface đã nêu.
- Prompt cụ thể cho HyDE, multi-query, CRAG grader, router, câu trả lời (miễn là dùng chung prompt trả lời cho mọi pipeline).
- Cách gọi Gemini (SDK `google-genai`) và cách nối RAGAS với Gemini; phiên bản ragas cụ thể (ghim).
- Batch size embedding, tham số HNSW, ngưỡng từ chối (chọn trên tập train, không phải test).
- Thứ tự làm: ưu tiên ingest → P1–P4 + benchmark truy hồi → API chat → P5–P9 → đánh giá câu trả lời.

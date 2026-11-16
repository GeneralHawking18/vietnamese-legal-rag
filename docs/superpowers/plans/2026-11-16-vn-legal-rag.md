# Chatbot pháp luật VN + so sánh phương pháp RAG — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Chatbot pháp luật tiếng Việt (FastAPI) với 9 pipeline RAG (P1–P9) cắm-rút được, và CLI benchmark so sánh chúng trên bộ Zalo Legal 2021.

**Architecture:** AI Feature-based Clean Architecture: feature `legal_qa` (lõi RAG + API) và `evaluation` (benchmark + CLI). Pipeline là service lắp ghép ở `ai/rag/pipelines/`, use case chỉ chọn theo tên qua `IPipelineRegistry`. Một lõi, hai cửa vào.

**Tech Stack:** Python 3.13, uv, FastAPI, dependency-injector, Loguru, pydantic-settings, Typer, psycopg 3 + pgvector (Docker `pgvector/pgvector:pg16`), sentence-transformers (bge-m3, bge-reranker-v2-m3), bm25s, pyvi, ragas (ghim), pytest.

**Spec:** `docs/superpowers/specs/2026-11-16-vn-legal-rag-design.md`

## Global Constraints

- Quy chuẩn ai-clean-arch: domain không import thư viện ngoài; UseCase `@dataclass`, không `_private_method`; typed exceptions; `from src.core.logging import logger`; docstring Google tiếng Việt; file trong `ai/rag/` có tiền tố thư viện.
- LLM mặc định: provider `claude_cli` = `claude -p --model haiku --tools "" --setting-sources "" --no-session-persistence --output-format json --system-prompt <...>`, prompt qua stdin. Thay được bằng `gemini` / `ollama` qua `LLM_PROVIDER`. CLI không chỉnh được temperature → ghi nhận trong report; dùng cache để kết quả lặp lại được.
- Mọi lời gọi LLM đi qua cache đĩa `artifacts/llm_cache.sqlite` (khoá sha256 của provider+model+system+prompt).
- K cuối = 5 điều; 50 ứng viên trước rerank; RRF k = 60; seed tập con = 42; tập con LLM = 150 câu test; đánh giá câu trả lời = 50 câu.
- Chấm truy hồi ở mức điều (`article_id`), gộp chunk cùng điều lấy hạng cao nhất.
- Không ghi key/secret ra log.

## Review Focus

1. Điều luật rất dài (55.000 từ) → chunker cắt theo khoản rồi theo cửa sổ, không có chunk vượt ~400 từ; embedder không tràn bộ nhớ. Test trong Task 2.
2. LLM trả về JSON hỏng / có rào ```json → parser chịu được, retry 1 lần, rồi fallback an toàn (HyDE dùng câu hỏi gốc; router chọn hybrid). Test trong Task 6 và 7.
3. Câu trả lời trích dẫn `article_id` không có trong context → bị loại; không còn trích dẫn nào → `refused=True`. Test trong Task 8.
4. Benchmark bị dừng giữa chừng (Ctrl+C, hết hạn mức, CLI lỗi) → chạy lại tiếp từ câu chưa có, không mất kết quả. Test trong Task 10.
5. Câu hỏi rỗng / pipeline không tồn tại → 422 / 404 rõ ràng, không 500. Test trong Task 9.

---

### Task 1: Khung project, core, domain

**Files:** `pyproject.toml`, `docker-compose.yml`, `.env.example`, `.gitignore`, `src/core/{config,logging}.py`, `src/features/legal_qa/domain/{entities.py,exceptions.py,interfaces/*.py}`, `tests/features/legal_qa/domain/test_entities.py`

**Interfaces — Produces:**
- `LegalArticle(id:str, doc_id:str, title:str, text:str)`; `Chunk(id:str, article_id:str, text:str, ordinal:int)`; `RetrievedChunk(chunk:Chunk, score:float)`; `Citation(article_id:str, title:str, quote:str)`; `Answer(text:str, citations:list[Citation], refused:bool, pipeline:str, llm_calls:int, latency_ms:float)`; `RetrievalResult(article_ids:list[str], chunks:list[RetrievedChunk], llm_calls:int)` với method `top_articles(k)->list[str]` (khử trùng lặp giữ thứ tự).
- `Answer.validate_citations(allowed:set[str]) -> Answer` loại trích dẫn ngoài `allowed`, rỗng → `refused=True`.
- Interfaces (ABC): `IChunker.split(article)->list[Chunk]`; `IEmbedder.embed(texts, is_query:bool)->list[list[float]]`; `IVectorStore.upsert(chunks, vectors)`, `.search(vector, top_k)->list[RetrievedChunk]`; `ISparseRetriever.build(chunks)`, `.search(query, top_k)->list[RetrievedChunk]`; `IReranker.rerank(query, chunks, top_k)->list[RetrievedChunk]`; `ILLMProvider.complete(prompt, system="")->str`; `IArticleRepository.get_many(ids)->list[LegalArticle]`; `IRagPipeline.name`, `.retrieve(query)->RetrievalResult`; `IPipelineRegistry.get(name)->IRagPipeline`, `.names()->list[str]`; `IAnswerGenerator.generate(query, articles)->Answer`.
- Exceptions: `PipelineNotFoundError(name)`, `EmptyQuestionError`, `LLMProviderError`.

- [ ] Test: `test_top_articles_dedupes_keeping_best_rank`, `test_validate_citations_drops_unknown_and_refuses_when_empty`.
- [ ] Implement, `uv run pytest` PASS, commit.

### Task 2: Nạp dữ liệu và chunker

**Files:** `src/features/legal_qa/ai/rag/loaders/custom_zalo_loader.py`, `ai/rag/chunkers/custom_article_chunker.py`, tests tương ứng.

**Produces:** `load_corpus(path)->Iterator[LegalArticle]` (`doc_id` = phần trước `+`), `load_queries(path)->dict[str,str]`, `load_qrels(path)->dict[str,set[str]]`; `ArticleChunker(max_words=400, window=300, overlap=50)` hiện thực `IChunker`: điều ≤ max_words → 1 chunk; dài hơn → tách theo khoản (dòng bắt đầu `\d+\.`), khoản nào vẫn dài → cửa sổ trượt theo từ. Chunk text luôn bắt đầu bằng `title`.

- [ ] Test: điều ngắn → 1 chunk; điều 2.000 từ có 3 khoản → mọi chunk ≤ 400+len(title) từ, đủ nội dung; điều không có khoản dài 1.000 từ → cửa sổ có overlap. Commit.

### Task 3: BM25 tiếng Việt

**Files:** `ai/rag/retrievers/bm25s_retriever.py`, `ai/rag/tokenizers/pyvi_tokenizer.py`, test.

**Produces:** `vi_tokenize(text)->list[str]` (lowercase, pyvi `ViTokenizer`, bỏ dấu câu); `Bm25sRetriever(index_dir)` hiện thực `ISparseRetriever`, có `save()/load()`.

- [ ] Test: tìm "nghỉ phép năm" trên 3 chunk đồ chơi trả đúng chunk đứng đầu. Commit.

### Task 4: Embedder + pgvector

**Files:** `ai/rag/embeddings/sentence_transformers_embedder.py`, `infrastructure/repositories/pgvector_store.py`, `infrastructure/repositories/pg_article_repository.py`, `infrastructure/db.py` (schema), test integration `@pytest.mark.integration`.

**Produces:** `SentenceTransformersEmbedder(model="BAAI/bge-m3", device="mps", batch_size=32, max_seq_length=512)`; `PgVectorStore(dsn)` bảng `chunks(id text pk, article_id text, ordinal int, text text, embedding vector(1024))` + HNSW `vector_cosine_ops`; `PgArticleRepository(dsn)` bảng `articles(id, doc_id, title, text)`; `ensure_schema(dsn)`.

- [ ] Integration test: upsert 3 chunk vector giả → search trả đúng thứ tự cosine. Commit.

### Task 5: Fusion + reranker

**Files:** `ai/rag/fusion/custom_rrf.py`, `ai/rag/rerankers/sentence_transformers_reranker.py`, tests.

**Produces:** `rrf_fuse(lists:list[list[RetrievedChunk]], k=60, top_k=50)->list[RetrievedChunk]` (score = Σ 1/(k+rank), rank từ 1); `SentenceTransformersReranker(model="BAAI/bge-reranker-v2-m3", max_length=512)`.

- [ ] Test RRF: hai danh sách [a,b,c] và [c,a] → a đứng đầu, điểm a = 1/61+1/62. Commit.

### Task 6: LLM providers + cache

**Files:** `ai/providers/{claude_cli_provider,gemini_provider,ollama_provider,cached_provider,json_utils}.py`, tests.

**Produces:** `ClaudeCliProvider(model="haiku", timeout=120)` (subprocess, đọc `result` trong JSON, `is_error` → `LLMProviderError`, retry 2 lần backoff); `GeminiProvider(model, api_key)` (google-genai, đếm quota/ngày `DAILY_LIMIT`); `OllamaProvider(model, host)`; `CachedLLMProvider(inner, path)` sqlite, thread-safe, đếm `calls`/`cache_hits`; `parse_json_loose(text)->dict|list` bỏ rào ```json, lấy khối `{...}`/`[...]` đầu tiên, lỗi → `LLMProviderError`.

- [ ] Test: cache hit không gọi inner lần 2; `parse_json_loose` với rào code và chữ thừa; provider CLI với `subprocess.run` mock trả `is_error`. Commit.

### Task 7: Pipelines P1–P9 + registry

**Files:** `ai/rag/pipelines/custom_{sparse,dense,hybrid,rerank,parent_child,hyde,multi_query,corrective,agentic_router}_pipeline.py`, `ai/rag/pipelines/custom_registry.py`, `ai/providers/prompts.py`, test với fake components.

**Produces:** mỗi class hiện thực `IRagPipeline`, tên `P1_bm25, P2_dense, P3_hybrid, P4_hybrid_rerank, P5_parent_child, P6_hyde, P7_multi_query, P8_corrective, P9_agentic`. Tất cả trả `RetrievalResult` 10 điều đầu, `llm_calls` đếm đúng.
- P5: chunk con = cửa sổ 128 từ overlap 32 (index riêng: bảng `child_chunks` + BM25 riêng), truy hồi hybrid+rerank trên con, trả điều cha.
- P6: LLM viết đoạn văn bản luật giả định ~120 từ; dense search với embedding của (câu hỏi + đoạn giả định); rồi rerank bằng câu hỏi gốc. Lỗi LLM → dùng câu hỏi gốc.
- P7: LLM sinh 3 biến thể (JSON list); hybrid cho câu gốc + 3 biến thể, RRF, rerank bằng câu gốc.
- P8: P4 → LLM chấm top-5 (JSON `{"relevant":[ids], "rewrite": str|null}`); nếu không điều nào liên quan → tìm lại bằng `rewrite`, gộp RRF, rerank.
- P9: LLM chọn `{"tool":"bm25"|"dense"|"hybrid","query":str}` (bm25 khi có số hiệu văn bản/thuật ngữ chính xác); chạy công cụ + rerank; nếu điểm rerank top-1 < ngưỡng → lượt 2 với hybrid.
- `CustomPipelineRegistry(dict[str,IRagPipeline])`, `get` sai tên → `PipelineNotFoundError`.

- [ ] Test: fake retriever/LLM → P7 gọi LLM 1 lần và gộp 4 truy vấn; P6 khi LLM lỗi vẫn trả kết quả, `llm_calls=1`; P9 với JSON hỏng → dùng hybrid; registry sai tên raise. Commit.

### Task 8: Use cases + bộ sinh câu trả lời

**Files:** `application/use_cases/{ingest_corpus,retrieve,answer_question}.py`, `ai/rag/generators/custom_cited_answer_generator.py`, tests với mock.

**Produces:** `IngestCorpusUseCase(...).execute(IngestCommand(corpus_path, limit:int|None))`; `RetrieveUseCase(registry).execute(RetrieveCommand(question, pipeline))->RetrievalResult`; `AnswerQuestionUseCase(registry, articles, generator).execute(AnswerCommand(question, pipeline))->Answer` — câu rỗng → `EmptyQuestionError`; lấy 5 điều đầu; generator trả JSON `{"answer","citations":[{"article_id","quote"}],"insufficient":bool}`; validate citations; kèm câu miễn trừ cố định `DISCLAIMER = "Thông tin chỉ mang tính tham khảo, không phải tư vấn pháp lý. Dữ liệu văn bản đến năm 2021."`.

- [ ] Test: generator trích dẫn id lạ → bị loại; `insufficient=true` → `refused=True`; câu rỗng raise. Commit.

### Task 9: API + DI

**Files:** `presentation/di_container.py`, `presentation/controllers/http_chat_controller.py`, `presentation/presenters/http_chat_presenter.py`, `src/main.py`, test với TestClient + container override.

**Produces:** `POST /chat {question, pipeline="P4_hybrid_rerank"}` → `{answer, citations, pipeline, latency_ms, refused, disclaimer}`; `GET /pipelines`. `PipelineNotFoundError`→404, `EmptyQuestionError`→422.

- [ ] Test 3 nhánh. Commit.

### Task 10: Benchmark truy hồi + CLI

**Files:** `features/evaluation/domain/metrics.py`, `features/evaluation/application/use_cases/run_retrieval_benchmark.py`, `features/evaluation/infrastructure/jsonl_result_store.py`, `features/evaluation/presentation/cli.py` (Typer: `ingest`, `bench`, `report`, `answer-eval`), tests.

**Produces:** `hit_at_k, recall_at_k, mrr_at_k, ndcg_at_k(ranked:list[str], relevant:set[str], k)->float`; `JsonlResultStore(dir)` `.done(pipeline)->set[qid]`, `.append(pipeline, row)`; bench chạy song song theo luồng (`--workers`), ghi từng dòng ngay, bỏ qua qid đã có; `report` tổng hợp `summary.md` + `summary.csv` (Hit@1/5/10, MRR@10, nDCG@10, Recall@5, latency p50/p95, LLM calls/câu) cho tập đầy đủ và tập con 150.

- [ ] Test metrics: ranked [b,a,c], rel {a} → MRR 0.5, Hit@1 0, nDCG@10 = 1/log2(3). Test resume: store có 2 qid → bench chỉ chạy qid còn lại. Commit.

### Task 11: Đánh giá câu trả lời

**Files:** `features/evaluation/application/use_cases/run_answer_eval.py`, `features/evaluation/ai/ragas_judge.py`, test.

**Produces:** chạy `AnswerQuestionUseCase` cho 50 câu × {P2,P4,P7,P8}; chỉ số tự viết: citation validity, refusal rate, gold-article-cited rate (điều đúng của Zalo có được trích dẫn không); RAGAS faithfulness + answer relevancy qua wrapper LLM dùng `ILLMProvider` (nếu ragas không chạy được với provider → ghi lý do vào report, vẫn giữ chỉ số tự viết); xuất `manual_review.csv` 30 dòng để người dùng chấm tay.

- [ ] Test chỉ số tự viết với Answer giả. Commit.

### Task 12: Chạy thật qua đêm

- [ ] `docker compose up -d`; `uv run legal-rag ingest` (embed toàn bộ chunk, build BM25, child index).
- [ ] `uv run legal-rag bench --pipelines P1..P5 --split test` (788 câu); `--pipelines P6..P9 --subset 150`.
- [ ] `uv run legal-rag answer-eval`; `uv run legal-rag report`.
- [ ] README: cách chạy, kết quả, giới hạn đã biết.

"""Dependency Injection Container cho legal_qa (dependency-injector)."""
from dependency_injector import containers, providers

from src.core.config import settings
from src.features.legal_qa.ai.providers.cached_provider import CachedLLMProvider
from src.features.legal_qa.ai.rag.chunkers.custom_article_chunker import ArticleChunker, WindowChunker
from src.features.legal_qa.ai.rag.generators.custom_cited_answer_generator import CitedAnswerGenerator
from src.features.legal_qa.ai.rag.indexers.custom_corpus_indexer import CorpusIndexer
from src.features.legal_qa.ai.rag.pipelines import custom_pipelines as P
from src.features.legal_qa.ai.rag.retrievers.bm25s_retriever import Bm25sRetriever
from src.features.legal_qa.application.use_cases.answer_question import AnswerQuestionUseCase, RetrieveUseCase
from src.features.legal_qa.application.use_cases.ingest_corpus import IngestCorpusUseCase
from src.features.legal_qa.infrastructure.db import PgConnectionPool
from src.features.legal_qa.infrastructure.repositories.pg_article_repository import PgArticleRepository
from src.features.legal_qa.infrastructure.repositories.pgvector_store import PgVectorStore


def _embedder():
    from src.features.legal_qa.ai.rag.embeddings.sentence_transformers_embedder import SentenceTransformersEmbedder

    return SentenceTransformersEmbedder(settings.EMBED_MODEL, device=settings.DEVICE)


def _reranker():
    from src.features.legal_qa.ai.rag.rerankers.sentence_transformers_reranker import SentenceTransformersReranker

    return SentenceTransformersReranker(settings.RERANK_MODEL, device=settings.DEVICE)


def _raw_llm():
    """Chọn provider theo LLM_PROVIDER."""
    if settings.LLM_PROVIDER == "gemini":
        from src.features.legal_qa.ai.providers.gemini_provider import GeminiProvider

        return GeminiProvider(settings.LLM_MODEL, settings.GEMINI_API_KEY, settings.GEMINI_DAILY_LIMIT,
                              settings.ARTIFACTS_DIR / "gemini_quota.json")
    if settings.LLM_PROVIDER == "ollama":
        from src.features.legal_qa.ai.providers.ollama_provider import OllamaProvider

        return OllamaProvider(settings.LLM_MODEL, settings.OLLAMA_HOST)
    from src.features.legal_qa.ai.providers.claude_cli_provider import ClaudeCliProvider

    return ClaudeCliProvider(settings.LLM_MODEL)


def _graph():
    from src.features.legal_qa.ai.rag.graph.custom_citation_graph import load_graph

    path = settings.ARTIFACTS_DIR / "citation_graph.json"
    return load_graph(path) if path.exists() else {}


def _loaded_bm25(path):
    return Bm25sRetriever(path).load()


class LegalQAContainer(containers.DeclarativeContainer):
    """Singleton cho model/kết nối; Factory cho use case."""

    pool = providers.Singleton(PgConnectionPool, settings.DATABASE_DSN)
    embedder = providers.Singleton(_embedder)
    reranker = providers.Singleton(_reranker)
    llm = providers.Singleton(CachedLLMProvider, inner=providers.Singleton(_raw_llm),
                              path=settings.ARTIFACTS_DIR / "llm_cache.sqlite",
                              namespace=f"{settings.LLM_PROVIDER}:{settings.LLM_MODEL}")

    article_repo = providers.Singleton(PgArticleRepository, pool)
    chunk_store = providers.Singleton(PgVectorStore, pool, "chunks")
    child_store = providers.Singleton(PgVectorStore, pool, "child_chunks")

    indexers = providers.List(
        providers.Factory(CorpusIndexer, ArticleChunker(), embedder, chunk_store,
                          providers.Factory(Bm25sRetriever, settings.ARTIFACTS_DIR / "bm25_chunks")),
        providers.Factory(CorpusIndexer, WindowChunker(), embedder, child_store,
                          providers.Factory(Bm25sRetriever, settings.ARTIFACTS_DIR / "bm25_child")),
    )
    ingest_use_case = providers.Factory(IngestCorpusUseCase, article_repo=article_repo, indexers=indexers)

    kit = providers.Singleton(P.SearchKit, providers.Singleton(_loaded_bm25, settings.ARTIFACTS_DIR / "bm25_chunks"),
                              chunk_store, embedder, reranker)
    child_kit = providers.Singleton(P.SearchKit, providers.Singleton(_loaded_bm25, settings.ARTIFACTS_DIR / "bm25_child"),
                                    child_store, embedder, reranker)

    registry = providers.Singleton(P.CustomPipelineRegistry, providers.Dict({
        "P1_bm25": providers.Singleton(P.SparsePipeline, kit),
        "P2_dense": providers.Singleton(P.DensePipeline, kit),
        "P3_hybrid": providers.Singleton(P.HybridPipeline, kit),
        "P4_hybrid_rerank": providers.Singleton(P.RerankPipeline, kit),
        "P5_parent_child": providers.Singleton(P.ParentChildPipeline, child_kit),
        "P6_hyde": providers.Singleton(P.HydePipeline, kit, llm),
        "P7_multi_query": providers.Singleton(P.MultiQueryPipeline, kit, llm),
        "P8_corrective": providers.Singleton(P.CorrectivePipeline, kit, llm),
        "P9_agentic": providers.Singleton(P.AgenticRouterPipeline, kit, llm),
        "P10_graph": providers.Singleton(P.GraphExpansionPipeline, kit, providers.Singleton(_graph)),
    }))
    generator = providers.Singleton(CitedAnswerGenerator, llm)
    retrieve_use_case = providers.Factory(RetrieveUseCase, registry)
    answer_use_case = providers.Factory(AnswerQuestionUseCase, retrieve_use_case, article_repo, generator)

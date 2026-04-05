from __future__ import annotations

from app.core.config import Settings
from app.rag.chunking import SemanticMarkdownChunker
from app.rag.embeddings import EmbeddingService
from app.rag.evaluation import FaithfulnessEvaluator
from app.rag.generation import GeneratorRouter, LocalGroundedGenerator, OpenAIChatGenerator
from app.rag.repository import JsonRepository
from app.rag.retrieval import HybridRetriever
from app.rag.schemas import Citation, IngestDocument, IngestResult, QueryResponse
from app.rag.text import matches_term, significant_terms
from app.rag.vector_store import QdrantVectorStore


class RAGService:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.repository = JsonRepository(settings.repository_path)
        self.chunker = SemanticMarkdownChunker(
            max_chars=settings.chunk_max_chars,
            min_chars=settings.chunk_min_chars,
        )
        self.embeddings = EmbeddingService(settings.embedding_model)
        self.vector_store = QdrantVectorStore(
            url=settings.qdrant_url,
            collection_name=settings.qdrant_collection,
            vector_size=self.embeddings.vector_size,
            startup_timeout_seconds=settings.qdrant_startup_timeout_seconds,
        )
        self.retriever = HybridRetriever(
            embeddings=self.embeddings,
            vector_store=self.vector_store,
            dense_top_k=settings.dense_top_k,
            sparse_top_k=settings.sparse_top_k,
        )
        self.generator = self._build_generator()
        self.evaluator = FaithfulnessEvaluator(
            embeddings=self.embeddings,
            unsupported_threshold=settings.unsupported_threshold,
        )

        existing_chunks = self.repository.list_chunks()
        if existing_chunks:
            self.vector_store.upsert_chunks(existing_chunks)
            self.retriever.rebuild(existing_chunks)

    def _build_generator(self):
        local_generator = LocalGroundedGenerator(
            embeddings=self.embeddings,
            answer_sentence_limit=self.settings.answer_sentence_limit,
        )
        if self.settings.generator_backend == "openai" and self.settings.openai_api_key:
            openai_generator = OpenAIChatGenerator(
                api_key=self.settings.openai_api_key,
                model=self.settings.openai_model,
            )
            return GeneratorRouter(primary=openai_generator, fallback=local_generator)
        return local_generator

    def health(self) -> dict[str, object]:
        return {
            "status": "ok",
            "documents": self.repository.document_count(),
            "chunks": self.repository.chunk_count(),
            "generator_backend": self.generator.backend_name,
            "embedding_model": self.embeddings.model_name,
        }

    def list_documents(self):
        return self.repository.list_documents()

    def ingest_documents(self, documents: list[IngestDocument]) -> IngestResult:
        ingested_chunks = 0
        document_ids: list[str] = []

        for document in documents:
            chunks = self.chunker.chunk_document(document)
            if not chunks:
                continue

            embeddings = self.embeddings.embed_texts([chunk.content for chunk in chunks])
            enriched_chunks = [
                chunk.model_copy(update={"embedding": vector})
                for chunk, vector in zip(chunks, embeddings, strict=True)
            ]
            previous_chunk_ids = set(self.repository.chunk_ids_for_document(document.document_id))
            self.vector_store.upsert_chunks(enriched_chunks)
            new_chunk_ids = {chunk.chunk_id for chunk in enriched_chunks}
            stale_chunk_ids = sorted(previous_chunk_ids - new_chunk_ids)
            self.vector_store.delete_chunks(stale_chunk_ids)
            self.repository.upsert_document(document, enriched_chunks)

            ingested_chunks += len(enriched_chunks)
            document_ids.append(document.document_id)

        self.retriever.rebuild(self.repository.list_chunks())
        return IngestResult(
            ingested_documents=len(document_ids),
            ingested_chunks=ingested_chunks,
            document_ids=document_ids,
        )

    def answer_query(self, query: str, *, top_k: int | None = None) -> QueryResponse:
        retrieved_chunks = self.retriever.retrieve(
            query,
            top_k=top_k or self.settings.retrieval_top_k,
        )
        answer = self.generator.generate(query, retrieved_chunks)
        faithfulness = self.evaluator.evaluate(answer, retrieved_chunks)
        citations = [
            Citation(
                chunk_id=chunk.chunk_id,
                document_id=chunk.document_id,
                title=chunk.title,
                section_path=chunk.section_path,
            )
            for chunk in self._select_citation_chunks(query, retrieved_chunks)
        ]
        return QueryResponse(
            query=query,
            answer=answer,
            citations=citations,
            retrieved_chunks=retrieved_chunks,
            faithfulness=faithfulness,
            generator_backend=self.generator.backend_name,
        )

    def _select_citation_chunks(self, query: str, retrieved_chunks):
        if not retrieved_chunks:
            return []

        query_terms = significant_terms(query)
        top_score = retrieved_chunks[0].rerank_score
        threshold = max(0.2, top_score * 0.75)
        filtered = [
            chunk
            for chunk in retrieved_chunks
            if chunk.rerank_score >= threshold
        ]
        filtered = [
            chunk
            for chunk in filtered
            if self._citation_overlap(query_terms, chunk) > 0.0
        ] or filtered
        if len(filtered) < 2:
            filtered = retrieved_chunks[:2]
        return filtered[:3]

    def _citation_overlap(self, query_terms: list[str], chunk) -> float:
        if not query_terms:
            return 0.0
        haystack = f"{chunk.title} {chunk.section_path} {chunk.content}".lower()
        hits = sum(1 for term in query_terms if matches_term(term, haystack))
        return hits / len(query_terms)

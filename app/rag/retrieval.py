from __future__ import annotations

from rank_bm25 import BM25Okapi

from app.rag.embeddings import EmbeddingService
from app.rag.schemas import ChunkRecord, RetrievedChunk
from app.rag.text import matches_term, significant_terms, tokenize
from app.rag.vector_store import QdrantVectorStore


def _normalize_scores(scores: dict[str, float]) -> dict[str, float]:
    if not scores:
        return {}
    min_score = min(scores.values())
    max_score = max(scores.values())
    if max_score == min_score:
        return {key: 1.0 if max_score > 0 else 0.0 for key in scores}
    return {
        key: (value - min_score) / (max_score - min_score)
        for key, value in scores.items()
    }


class HybridRetriever:
    def __init__(
        self,
        *,
        embeddings: EmbeddingService,
        vector_store: QdrantVectorStore,
        dense_top_k: int,
        sparse_top_k: int,
    ) -> None:
        self.embeddings = embeddings
        self.vector_store = vector_store
        self.dense_top_k = dense_top_k
        self.sparse_top_k = sparse_top_k
        self._chunks: dict[str, ChunkRecord] = {}
        self._chunk_ids: list[str] = []
        self._bm25: BM25Okapi | None = None

    def rebuild(self, chunks: list[ChunkRecord]) -> None:
        self._chunks = {chunk.chunk_id: chunk for chunk in chunks}
        self._chunk_ids = [chunk.chunk_id for chunk in chunks]
        tokenized_corpus = [
            tokenize(f"{chunk.title} {chunk.section_path} {chunk.content}") for chunk in chunks
        ]
        self._bm25 = BM25Okapi(tokenized_corpus) if tokenized_corpus else None

    def retrieve(self, query: str, *, top_k: int) -> list[RetrievedChunk]:
        if not self._chunks:
            return []

        query_vector = self.embeddings.embed_query(query)
        dense_hits = dict(self.vector_store.search(query_vector, limit=self.dense_top_k))
        dense_scores = _normalize_scores(dense_hits)

        sparse_hits: dict[str, float] = {}
        if self._bm25 is not None:
            sparse_scores = self._bm25.get_scores(tokenize(query))
            sparse_pairs = list(zip(self._chunk_ids, sparse_scores, strict=True))
            sparse_pairs.sort(key=lambda item: item[1], reverse=True)
            sparse_hits = {
                chunk_id: float(score)
                for chunk_id, score in sparse_pairs[: self.sparse_top_k]
                if score > 0
            }
        sparse_scores = _normalize_scores(sparse_hits)

        candidate_ids = set(dense_hits) | set(sparse_hits)
        if not candidate_ids:
            return []

        query_terms = significant_terms(query)
        results: list[RetrievedChunk] = []
        for chunk_id in candidate_ids:
            chunk = self._chunks[chunk_id]
            dense_score = dense_scores.get(chunk_id)
            if dense_score is None and chunk.embedding:
                dense_score = max(
                    self.embeddings.cosine_similarity(query_vector, chunk.embedding),
                    0.0,
                )
            dense_score = dense_score or 0.0

            sparse_score = sparse_scores.get(chunk_id, 0.0)
            lexical_score = self._lexical_overlap(query_terms, chunk)
            heading_score = self._heading_overlap(query_terms, chunk)
            rerank_score = (
                (0.5 * dense_score)
                + (0.25 * sparse_score)
                + (0.15 * lexical_score)
                + (0.1 * heading_score)
            )

            results.append(
                RetrievedChunk(
                    chunk_id=chunk.chunk_id,
                    document_id=chunk.document_id,
                    title=chunk.title,
                    section_path=chunk.section_path,
                    content=chunk.content,
                    dense_score=round(dense_score, 4),
                    sparse_score=round(sparse_score, 4),
                    rerank_score=round(rerank_score, 4),
                )
            )

        results.sort(key=lambda chunk: chunk.rerank_score, reverse=True)
        return results[:top_k]

    def _lexical_overlap(self, query_terms: list[str], chunk: ChunkRecord) -> float:
        if not query_terms:
            return 0.0
        haystack = f"{chunk.title} {chunk.section_path} {chunk.content}".lower()
        hits = sum(1 for term in query_terms if matches_term(term, haystack))
        return hits / len(query_terms)

    def _heading_overlap(self, query_terms: list[str], chunk: ChunkRecord) -> float:
        if not query_terms:
            return 0.0
        heading_text = f"{chunk.title} {chunk.section_path}".lower()
        hits = sum(1 for term in query_terms if matches_term(term, heading_text))
        return hits / len(query_terms)

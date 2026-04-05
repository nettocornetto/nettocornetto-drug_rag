from __future__ import annotations

from pydantic import BaseModel, Field


class IngestDocument(BaseModel):
    document_id: str
    title: str
    content: str
    metadata: dict[str, str] = Field(default_factory=dict)


class DocumentSummary(BaseModel):
    document_id: str
    title: str
    metadata: dict[str, str] = Field(default_factory=dict)


class ChunkRecord(BaseModel):
    chunk_id: str
    document_id: str
    title: str
    section_path: str
    content: str
    chunk_index: int
    metadata: dict[str, str] = Field(default_factory=dict)
    embedding: list[float] | None = None


class RetrievedChunk(BaseModel):
    chunk_id: str
    document_id: str
    title: str
    section_path: str
    content: str
    dense_score: float = 0.0
    sparse_score: float = 0.0
    rerank_score: float = 0.0


class Citation(BaseModel):
    chunk_id: str
    document_id: str
    title: str
    section_path: str


class FaithfulnessResult(BaseModel):
    score: float
    supported_sentences: int
    total_sentences: int
    unsupported_claims: list[str] = Field(default_factory=list)


class IngestResult(BaseModel):
    ingested_documents: int
    ingested_chunks: int
    document_ids: list[str]


class QueryRequest(BaseModel):
    query: str
    top_k: int | None = None


class QueryResponse(BaseModel):
    query: str
    answer: str
    citations: list[Citation]
    retrieved_chunks: list[RetrievedChunk]
    faithfulness: FaithfulnessResult
    generator_backend: str

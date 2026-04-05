from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, Request

from app.rag.schemas import IngestDocument, IngestResult, QueryRequest, QueryResponse
from app.rag.service import RAGService

router = APIRouter()


def get_rag_service(request: Request) -> RAGService:
    return request.app.state.rag_service


@router.get("/")
def root() -> dict[str, str]:
    return {"message": "MSD Vietnam Pharma Sales RAG Demo"}


@router.get("/health")
def health(service: Annotated[RAGService, Depends(get_rag_service)]) -> dict[str, object]:
    return service.health()


@router.get("/api/v1/documents")
def list_documents(service: Annotated[RAGService, Depends(get_rag_service)]):
    return service.list_documents()


@router.post("/api/v1/ingest", response_model=IngestResult)
def ingest_documents(
    documents: list[IngestDocument],
    service: Annotated[RAGService, Depends(get_rag_service)],
) -> IngestResult:
    return service.ingest_documents(documents)


@router.post("/api/v1/query", response_model=QueryResponse)
def query_documents(
    request: QueryRequest,
    service: Annotated[RAGService, Depends(get_rag_service)],
) -> QueryResponse:
    return service.answer_query(request.query, top_k=request.top_k)

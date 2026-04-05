from __future__ import annotations

import json
import threading
from pathlib import Path

from app.rag.schemas import ChunkRecord, DocumentSummary, IngestDocument


class JsonRepository:
    def __init__(self, path: Path) -> None:
        self.path = path
        self._lock = threading.Lock()
        self._documents: dict[str, IngestDocument] = {}
        self._chunks: dict[str, ChunkRecord] = {}
        self._load()

    def _load(self) -> None:
        if not self.path.exists():
            return

        payload = json.loads(self.path.read_text(encoding="utf-8"))
        self._documents = {
            doc["document_id"]: IngestDocument.model_validate(doc)
            for doc in payload.get("documents", [])
        }
        self._chunks = {
            chunk["chunk_id"]: ChunkRecord.model_validate(chunk)
            for chunk in payload.get("chunks", [])
        }

    def _save(self) -> None:
        payload = {
            "documents": [document.model_dump() for document in self._documents.values()],
            "chunks": [chunk.model_dump() for chunk in self._chunks.values()],
        }
        self.path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def upsert_document(self, document: IngestDocument, chunks: list[ChunkRecord]) -> list[str]:
        with self._lock:
            replaced_chunk_ids = [
                chunk_id
                for chunk_id, chunk in self._chunks.items()
                if chunk.document_id == document.document_id
            ]
            for chunk_id in replaced_chunk_ids:
                self._chunks.pop(chunk_id, None)

            self._documents[document.document_id] = document
            for chunk in chunks:
                self._chunks[chunk.chunk_id] = chunk
            self._save()
        return replaced_chunk_ids

    def list_documents(self) -> list[DocumentSummary]:
        return [
            DocumentSummary(
                document_id=document.document_id,
                title=document.title,
                metadata=document.metadata,
            )
            for document in self._documents.values()
        ]

    def list_chunks(self) -> list[ChunkRecord]:
        return sorted(self._chunks.values(), key=lambda chunk: chunk.chunk_id)

    def chunk_ids_for_document(self, document_id: str) -> list[str]:
        return [
            chunk.chunk_id
            for chunk in self._chunks.values()
            if chunk.document_id == document_id
        ]

    def chunk_map(self) -> dict[str, ChunkRecord]:
        return dict(self._chunks)

    def chunk_count(self) -> int:
        return len(self._chunks)

    def document_count(self) -> int:
        return len(self._documents)

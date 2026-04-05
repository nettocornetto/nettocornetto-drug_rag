from __future__ import annotations

import time
import uuid

from qdrant_client import QdrantClient, models

from app.rag.schemas import ChunkRecord


class QdrantVectorStore:
    def __init__(
        self,
        *,
        url: str,
        collection_name: str,
        vector_size: int,
        startup_timeout_seconds: int,
    ) -> None:
        self.collection_name = collection_name
        self._client = self._build_client(url)
        self._vector_size = vector_size
        self._wait_until_ready(startup_timeout_seconds)

    def _build_client(self, url: str) -> QdrantClient:
        if url == ":memory:":
            return QdrantClient(location=":memory:")
        if url.startswith("file://"):
            return QdrantClient(path=url.removeprefix("file://"))
        return QdrantClient(url=url)

    def _wait_until_ready(self, startup_timeout_seconds: int) -> None:
        deadline = time.time() + startup_timeout_seconds
        while True:
            try:
                self._ensure_collection()
                return
            except Exception:
                if time.time() >= deadline:
                    raise
                time.sleep(2)

    def _ensure_collection(self) -> None:
        if self._client.collection_exists(self.collection_name):
            return
        self._client.create_collection(
            collection_name=self.collection_name,
            vectors_config=models.VectorParams(
                size=self._vector_size,
                distance=models.Distance.COSINE,
            ),
        )

    def upsert_chunks(self, chunks: list[ChunkRecord]) -> None:
        if not chunks:
            return

        self._client.upsert(
            collection_name=self.collection_name,
            wait=True,
            points=[
                models.PointStruct(
                    id=self._point_id(chunk.chunk_id),
                    vector=chunk.embedding,
                    payload={
                        "chunk_id": chunk.chunk_id,
                        "document_id": chunk.document_id,
                        "title": chunk.title,
                        "section_path": chunk.section_path,
                    },
                )
                for chunk in chunks
                if chunk.embedding is not None
            ],
        )

    def delete_chunks(self, chunk_ids: list[str]) -> None:
        if not chunk_ids:
            return
        self._client.delete(
            collection_name=self.collection_name,
            points_selector=models.PointIdsList(
                points=[self._point_id(chunk_id) for chunk_id in chunk_ids]
            ),
            wait=True,
        )

    def search(self, query_vector: list[float], limit: int) -> list[tuple[str, float]]:
        response = self._client.query_points(
            collection_name=self.collection_name,
            query=query_vector,
            limit=limit,
            with_payload=True,
        )
        results: list[tuple[str, float]] = []
        for hit in response.points:
            payload = hit.payload or {}
            chunk_id = payload.get("chunk_id", str(hit.id))
            results.append((str(chunk_id), float(hit.score)))
        return results

    def _point_id(self, chunk_id: str) -> str:
        return str(uuid.uuid5(uuid.NAMESPACE_URL, f"msd-vietnam-rag::{chunk_id}"))

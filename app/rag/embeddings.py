from __future__ import annotations

from collections.abc import Iterable

import numpy as np
from fastembed import TextEmbedding


class EmbeddingService:
    def __init__(self, model_name: str) -> None:
        self.model_name = model_name
        self._model = TextEmbedding(model_name=model_name)
        self._vector_size = len(self.embed_query("warmup"))

    @property
    def vector_size(self) -> int:
        return self._vector_size

    def embed_query(self, text: str) -> list[float]:
        return self.embed_texts([text])[0]

    def embed_texts(self, texts: Iterable[str]) -> list[list[float]]:
        return [vector.tolist() for vector in self._model.embed(list(texts))]

    def cosine_similarity(self, left: list[float], right: list[float]) -> float:
        left_vector = np.array(left)
        right_vector = np.array(right)
        denominator = float(np.linalg.norm(left_vector) * np.linalg.norm(right_vector))
        if denominator == 0:
            return 0.0
        return float(np.dot(left_vector, right_vector) / denominator)

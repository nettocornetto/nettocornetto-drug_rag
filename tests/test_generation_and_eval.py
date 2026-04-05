from app.rag.evaluation import FaithfulnessEvaluator
from app.rag.generation import LocalGroundedGenerator
from app.rag.schemas import RetrievedChunk


class FakeEmbeddings:
    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)

    def embed_texts(self, texts):
        return [self._embed(text) for text in texts]

    def cosine_similarity(self, left, right) -> float:
        dot = sum(a * b for a, b in zip(left, right, strict=True))
        left_norm = sum(a * a for a in left) ** 0.5
        right_norm = sum(a * a for a in right) ** 0.5
        if left_norm == 0 or right_norm == 0:
            return 0.0
        return dot / (left_norm * right_norm)

    def _embed(self, text: str) -> list[float]:
        lower = text.lower()
        return [
            1.0 if "gardasil" in lower else 0.0,
            1.0 if "hpv" in lower else 0.0,
            1.0 if "dose" in lower or "schedule" in lower else 0.0,
            1.0 if "0, 2, and 6 months" in lower else 0.0,
        ]


def test_local_generator_and_faithfulness_stay_grounded():
    chunk = RetrievedChunk(
        chunk_id="catalog-001",
        document_id="catalog",
        title="Catalog",
        section_path="Vaccines > GARDASIL 9",
        content=(
            "GARDASIL 9 is indicated for prevention of HPV-related cervical, vulvar, vaginal, "
            "anal, and certain head and neck diseases. The standard schedule is 0, 2, and 6 months."
        ),
        dense_score=0.9,
        sparse_score=0.8,
        rerank_score=0.92,
    )

    embeddings = FakeEmbeddings()
    generator = LocalGroundedGenerator(embeddings=embeddings, answer_sentence_limit=3)
    answer = generator.generate(
        "What is GARDASIL 9 used for and what is the schedule?",
        [chunk],
    )

    evaluator = FaithfulnessEvaluator(embeddings=embeddings, unsupported_threshold=0.5)
    result = evaluator.evaluate(answer, [chunk])

    assert "GARDASIL 9" in answer
    assert result.score >= 0.9
    assert result.unsupported_claims == []

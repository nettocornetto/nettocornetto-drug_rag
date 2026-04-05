from __future__ import annotations

from app.rag.embeddings import EmbeddingService
from app.rag.schemas import FaithfulnessResult, RetrievedChunk
from app.rag.text import normalize_whitespace, split_sentences


class FaithfulnessEvaluator:
    def __init__(self, *, embeddings: EmbeddingService, unsupported_threshold: float) -> None:
        self.embeddings = embeddings
        self.unsupported_threshold = unsupported_threshold

    def evaluate(self, answer: str, retrieved_chunks: list[RetrievedChunk]) -> FaithfulnessResult:
        answer_sentences = [
            self._clean_sentence(sentence)
            for sentence in split_sentences(answer)
        ]
        answer_sentences = [sentence for sentence in answer_sentences if sentence]

        if not answer_sentences:
            return FaithfulnessResult(score=0.0, supported_sentences=0, total_sentences=0)

        if answer.strip() == "I don't know based on the retrieved MSD Vietnam documents.":
            return FaithfulnessResult(
                score=1.0,
                supported_sentences=len(answer_sentences),
                total_sentences=len(answer_sentences),
            )

        context_sentences = [
            sentence
            for chunk in retrieved_chunks
            for sentence in split_sentences(chunk.content)
        ]
        if not context_sentences:
            return FaithfulnessResult(
                score=0.0,
                supported_sentences=0,
                total_sentences=len(answer_sentences),
                unsupported_claims=answer_sentences,
            )

        answer_vectors = self.embeddings.embed_texts(answer_sentences)
        context_vectors = self.embeddings.embed_texts(context_sentences)

        unsupported_claims: list[str] = []
        supported_count = 0
        sentence_scores: list[float] = []
        for sentence, vector in zip(answer_sentences, answer_vectors, strict=True):
            max_similarity = max(
                self.embeddings.cosine_similarity(vector, context_vector)
                for context_vector in context_vectors
            )
            sentence_scores.append(max_similarity)
            if max_similarity >= self.unsupported_threshold:
                supported_count += 1
            else:
                unsupported_claims.append(sentence)

        overall_score = sum(sentence_scores) / len(sentence_scores)
        return FaithfulnessResult(
            score=round(overall_score, 4),
            supported_sentences=supported_count,
            total_sentences=len(answer_sentences),
            unsupported_claims=unsupported_claims,
        )

    def _clean_sentence(self, sentence: str) -> str:
        normalized = normalize_whitespace(sentence)
        normalized = normalized.removeprefix("Short answer:").strip()
        if normalized == "Supporting details:":
            return ""
        normalized = normalized.removeprefix("-").strip()
        return normalized

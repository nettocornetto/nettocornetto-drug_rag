from __future__ import annotations

from abc import ABC, abstractmethod

from openai import OpenAI

from app.rag.embeddings import EmbeddingService
from app.rag.schemas import RetrievedChunk
from app.rag.text import (
    matches_term,
    normalize_key,
    normalize_whitespace,
    significant_terms,
    split_sentences,
)

NO_ANSWER_TEXT = "I don't know based on the retrieved MSD Vietnam documents."


class AnswerGenerator(ABC):
    backend_name: str

    @abstractmethod
    def generate(self, query: str, retrieved_chunks: list[RetrievedChunk]) -> str:
        raise NotImplementedError


class LocalGroundedGenerator(AnswerGenerator):
    backend_name = "local"

    def __init__(self, *, embeddings: EmbeddingService, answer_sentence_limit: int) -> None:
        self.embeddings = embeddings
        self.answer_sentence_limit = answer_sentence_limit

    def generate(self, query: str, retrieved_chunks: list[RetrievedChunk]) -> str:
        if not retrieved_chunks or retrieved_chunks[0].rerank_score < 0.2:
            return NO_ANSWER_TEXT

        top_chunk_score = retrieved_chunks[0].rerank_score
        eligible_chunks = [
            chunk
            for chunk in retrieved_chunks
            if chunk.rerank_score >= max(0.25, top_chunk_score * 0.65)
        ]

        candidate_rows: list[tuple[str, RetrievedChunk]] = []
        seen: set[str] = set()
        for chunk in eligible_chunks:
            for sentence in split_sentences(chunk.content):
                cleaned_sentence = self._format_sentence(sentence)
                key = normalize_key(cleaned_sentence)
                if key in seen or len(sentence) < 24:
                    continue
                seen.add(key)
                candidate_rows.append((cleaned_sentence, chunk))

        if not candidate_rows:
            return NO_ANSWER_TEXT

        query_terms = significant_terms(query)
        query_vector = self.embeddings.embed_query(query)
        sentence_vectors = self.embeddings.embed_texts([sentence for sentence, _ in candidate_rows])

        scored: list[tuple[float, str, RetrievedChunk]] = []
        for (sentence, chunk), vector in zip(candidate_rows, sentence_vectors, strict=True):
            lexical_overlap = self._lexical_overlap(query_terms, sentence)
            numeric_bonus = self._numeric_bonus(query, sentence)
            similarity = max(self.embeddings.cosine_similarity(query_vector, vector), 0.0)
            if lexical_overlap == 0.0 and similarity < 0.6 and numeric_bonus == 0.0:
                continue
            score = (
                (0.45 * similarity)
                + (0.25 * lexical_overlap)
                + (0.15 * numeric_bonus)
                + (0.15 * chunk.rerank_score)
            )
            scored.append((score, sentence, chunk))

        scored.sort(key=lambda row: row[0], reverse=True)
        selected: list[tuple[str, RetrievedChunk]] = []
        selected_keys: set[str] = set()
        for _, sentence, chunk in scored:
            key = normalize_key(sentence)
            if key in selected_keys:
                continue
            selected_keys.add(key)
            selected.append((sentence, chunk))
            if len(selected) >= self.answer_sentence_limit:
                break

        if not selected:
            return NO_ANSWER_TEXT

        primary_sentence = selected[0][0]
        remaining = [
            sentence
            for sentence, _ in selected[1:]
            if sentence != primary_sentence
        ]

        lines = [f"Short answer: {normalize_whitespace(primary_sentence)}"]
        if remaining:
            lines.append("Supporting details:")
            for sentence in remaining:
                lines.append(f"- {self._format_sentence(sentence)}")

        return "\n".join(lines)

    def _lexical_overlap(self, query_terms: list[str], sentence: str) -> float:
        if not query_terms:
            return 0.0
        sentence_lower = sentence.lower()
        hits = sum(1 for term in query_terms if matches_term(term, sentence_lower))
        return hits / len(query_terms)

    def _numeric_bonus(self, query: str, sentence: str) -> float:
        query_lower = query.lower()
        sentence_lower = sentence.lower()
        asks_for_number = any(
            token in query_lower
            for token in {"dose", "dosage", "limit", "hours", "days", "mg", "kg"}
        )
        if not asks_for_number:
            return 0.0
        return 1.0 if any(character.isdigit() for character in sentence_lower) else 0.0

    def _format_sentence(self, sentence: str) -> str:
        cleaned = normalize_whitespace(sentence).lstrip("- ").strip()
        cleaned = cleaned.replace(": - ", ": ")
        cleaned = cleaned.replace(" - ", " ")
        return cleaned


class OpenAIChatGenerator(AnswerGenerator):
    backend_name = "openai"

    def __init__(self, *, api_key: str, model: str) -> None:
        self.client = OpenAI(api_key=api_key)
        self.model = model

    def generate(self, query: str, retrieved_chunks: list[RetrievedChunk]) -> str:
        if not retrieved_chunks:
            return NO_ANSWER_TEXT

        context = []
        for index, chunk in enumerate(retrieved_chunks, start=1):
            context.append(
                "\n".join(
                    [
                        f"[Source {index}] {chunk.title}",
                        f"Section: {chunk.section_path}",
                        chunk.content,
                    ]
                )
            )

        response = self.client.chat.completions.create(
            model=self.model,
            temperature=0.0,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You answer MSD Vietnam sales representatives using only "
                        "the retrieved context. "
                        "If the answer is not in the context, reply exactly with: "
                        f"{NO_ANSWER_TEXT} "
                        "Keep the answer concise. Start with 'Short answer:' and "
                        "then, if needed, add 'Supporting details:' followed by "
                        "bullet points. Do not invent facts."
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        f"Question:\n{query}\n\nRetrieved context:\n\n" + "\n\n".join(context)
                    ),
                },
            ],
        )
        content = response.choices[0].message.content
        return normalize_whitespace(content or NO_ANSWER_TEXT)


class GeneratorRouter(AnswerGenerator):
    def __init__(self, *, primary: AnswerGenerator, fallback: AnswerGenerator) -> None:
        self.primary = primary
        self.fallback = fallback
        self.backend_name = primary.backend_name

    def generate(self, query: str, retrieved_chunks: list[RetrievedChunk]) -> str:
        try:
            answer = self.primary.generate(query, retrieved_chunks)
            return answer or NO_ANSWER_TEXT
        except Exception:
            return self.fallback.generate(query, retrieved_chunks)

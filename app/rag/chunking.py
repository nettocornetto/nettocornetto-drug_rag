from __future__ import annotations

import re
from dataclasses import dataclass

from app.rag.schemas import ChunkRecord, IngestDocument
from app.rag.text import normalize_whitespace

HEADING_PATTERN = re.compile(r"^(#{1,6})\s+(.*)$")
CLAUSE_PATTERN = re.compile(r"^((Clause|Section|Step)\s+[A-Za-z0-9.-]+[:.]?|[0-9]+[.)]|[-*])\s+")


@dataclass
class Section:
    section_path: str
    body: str


class SemanticMarkdownChunker:
    def __init__(self, *, max_chars: int, min_chars: int) -> None:
        self.max_chars = max_chars
        self.min_chars = min_chars

    def chunk_document(self, document: IngestDocument) -> list[ChunkRecord]:
        sections = self._split_sections(document.content)
        chunks: list[ChunkRecord] = []
        chunk_index = 0

        for section in sections:
            for chunk_text in self._chunk_section(section.body):
                chunks.append(
                    ChunkRecord(
                        chunk_id=f"{document.document_id}-{chunk_index:03d}",
                        document_id=document.document_id,
                        title=document.title,
                        section_path=section.section_path,
                        content=chunk_text,
                        chunk_index=chunk_index,
                        metadata=document.metadata,
                    )
                )
                chunk_index += 1

        return chunks

    def _split_sections(self, content: str) -> list[Section]:
        heading_stack: list[str] = []
        current_lines: list[str] = []
        current_path = "Overview"
        sections: list[Section] = []

        def flush() -> None:
            body = normalize_whitespace("\n".join(current_lines))
            if body:
                sections.append(Section(section_path=current_path, body=body))

        for raw_line in content.splitlines():
            line = raw_line.rstrip()
            heading_match = HEADING_PATTERN.match(line.strip())
            if heading_match:
                flush()
                level = len(heading_match.group(1))
                heading = normalize_whitespace(heading_match.group(2))
                heading_stack[:] = heading_stack[: level - 1]
                heading_stack.append(heading)
                current_path = " > ".join(heading_stack)
                current_lines = []
                continue

            current_lines.append(line)

        flush()
        return sections or [Section(section_path="Overview", body=normalize_whitespace(content))]

    def _chunk_section(self, body: str) -> list[str]:
        units = self._semantic_units(body)
        if not units:
            return []

        chunks: list[str] = []
        buffer = ""

        for unit in units:
            candidate = f"{buffer}\n\n{unit}".strip() if buffer else unit
            if buffer and len(candidate) > self.max_chars:
                chunks.append(buffer)
                buffer = unit
                continue
            buffer = candidate

        if buffer:
            if chunks and len(buffer) < self.min_chars:
                chunks[-1] = f"{chunks[-1]}\n\n{buffer}".strip()
            else:
                chunks.append(buffer)

        return [normalize_whitespace(chunk) for chunk in chunks if normalize_whitespace(chunk)]

    def _semantic_units(self, body: str) -> list[str]:
        paragraphs = [part.strip() for part in re.split(r"\n\s*\n", body) if part.strip()]
        units: list[str] = []

        for paragraph in paragraphs:
            lines = [line.strip() for line in paragraph.splitlines() if line.strip()]
            if len(lines) <= 1:
                units.extend(self._split_long_block(paragraph))
                continue

            clause_lines = [line for line in lines if CLAUSE_PATTERN.match(line)]
            if clause_lines and len(clause_lines) >= max(2, len(lines) // 2):
                units.extend(self._group_clause_lines(lines))
                continue

            units.extend(self._split_long_block(" ".join(lines)))

        return units

    def _group_clause_lines(self, lines: list[str]) -> list[str]:
        groups: list[str] = []
        buffer: list[str] = []

        for line in lines:
            if CLAUSE_PATTERN.match(line) and buffer:
                groups.append(" ".join(buffer))
                buffer = [line]
                continue
            buffer.append(line)

        if buffer:
            groups.append(" ".join(buffer))

        return [normalize_whitespace(group) for group in groups if normalize_whitespace(group)]

    def _split_long_block(self, block: str) -> list[str]:
        block = normalize_whitespace(block)
        if len(block) <= self.max_chars:
            return [block]

        sentences = re.split(r"(?<=[.!?])\s+", block)
        groups: list[str] = []
        buffer = ""
        for sentence in sentences:
            sentence = normalize_whitespace(sentence)
            if not sentence:
                continue
            candidate = f"{buffer} {sentence}".strip() if buffer else sentence
            if buffer and len(candidate) > self.max_chars:
                groups.append(buffer)
                buffer = sentence
                continue
            buffer = candidate

        if buffer:
            groups.append(buffer)
        return groups

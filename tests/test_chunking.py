from app.rag.chunking import SemanticMarkdownChunker
from app.rag.schemas import IngestDocument


def test_semantic_chunker_preserves_heading_paths():
    document = IngestDocument(
        document_id="sample-doc",
        title="Sample Doc",
        content="""
# Policy Overview

The policy applies to all field representatives in Vietnam.

## Gifts

Clause 1. Promotional items are not allowed.

Clause 2. Educational meals must stay within the cap.
""",
    )

    chunker = SemanticMarkdownChunker(max_chars=140, min_chars=40)
    chunks = chunker.chunk_document(document)

    assert len(chunks) >= 2
    assert chunks[0].section_path == "Policy Overview"
    assert any(chunk.section_path == "Policy Overview > Gifts" for chunk in chunks)
    assert any("Promotional items are not allowed" in chunk.content for chunk in chunks)

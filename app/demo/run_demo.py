from __future__ import annotations

import json
import time
from pathlib import Path

import httpx

from app.core.config import get_settings
from app.rag.schemas import IngestDocument, QueryResponse

DEMO_QUERIES = [
    (
        "What are the approved indications and dosing schedule highlights for "
        "GARDASIL 9 in the MSD Vietnam catalog?"
    ),
    (
        "Can I give a gift or promotional item to an HCP, and what is the meal "
        "limit for group educational meals?"
    ),
    "Which HCMC hospitals belong to the South Cluster and usually need pre-booked appointments?",
    (
        "A doctor tells me a patient developed a rash after vaccination. What "
        "adverse event reporting steps should I follow?"
    ),
    (
        "What is the recommended BRIDION dose for reversal of moderate "
        "neuromuscular blockade in adults?"
    ),
]


def load_seed_documents(seed_dir: Path) -> list[IngestDocument]:
    documents: list[IngestDocument] = []
    for path in sorted(seed_dir.glob("*.md")):
        raw_content = path.read_text(encoding="utf-8")
        document_id = path.stem
        title = raw_content.splitlines()[0].lstrip("# ").strip()
        documents.append(
            IngestDocument(
                document_id=document_id,
                title=title,
                content=raw_content,
                metadata={"source_path": str(path)},
            )
        )
    return documents


def wait_for_api(base_url: str, timeout_seconds: int = 180) -> None:
    deadline = time.time() + timeout_seconds
    while time.time() < deadline:
        try:
            response = httpx.get(f"{base_url}/health", timeout=5.0)
            response.raise_for_status()
            return
        except httpx.HTTPError:
            time.sleep(2)
    raise TimeoutError(f"API was not healthy within {timeout_seconds} seconds.")


def write_report(output_dir: Path, results: list[QueryResponse]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "demo_report.json"
    markdown_path = output_dir / "demo_report.md"

    json_path.write_text(
        json.dumps([result.model_dump() for result in results], indent=2),
        encoding="utf-8",
    )

    lines = ["# MSD Vietnam Pharma Sales RAG Demo Report", ""]
    for result in results:
        lines.append(f"## Query: {result.query}")
        lines.append("")
        lines.append(result.answer)
        lines.append("")
        lines.append(
            f"- Faithfulness score: {result.faithfulness.score} "
            f"({result.faithfulness.supported_sentences}/"
            f"{result.faithfulness.total_sentences} supported sentences)"
        )
        lines.append("- Citations:")
        for citation in result.citations:
            lines.append(
                f"  - {citation.title} :: {citation.section_path} ({citation.chunk_id})"
            )
        if result.faithfulness.unsupported_claims:
            lines.append("- Unsupported claims flagged:")
            for claim in result.faithfulness.unsupported_claims:
                lines.append(f"  - {claim}")
        lines.append("")

    markdown_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    settings = get_settings()
    base_url = settings.api_base_url

    wait_for_api(base_url)
    documents = load_seed_documents(settings.seed_dir)

    with httpx.Client(base_url=base_url, timeout=120.0) as client:
        ingest_response = client.post(
            "/api/v1/ingest",
            json=[document.model_dump() for document in documents],
        )
        ingest_response.raise_for_status()

        results: list[QueryResponse] = []
        for query in DEMO_QUERIES:
            response = client.post("/api/v1/query", json={"query": query, "top_k": 5})
            response.raise_for_status()
            results.append(QueryResponse.model_validate(response.json()))

    write_report(settings.artifacts_dir, results)

    minimum_faithfulness = settings.demo_minimum_faithfulness
    failing = [result for result in results if result.faithfulness.score < minimum_faithfulness]
    for result in results:
        print("=" * 88)
        print(f"Query: {result.query}")
        print(result.answer)
        print(f"Faithfulness: {result.faithfulness.score}")

    if failing:
        raise SystemExit(
            f"Demo completed, but {len(failing)} queries scored below the faithfulness threshold "
            f"of {minimum_faithfulness}."
        )


if __name__ == "__main__":
    main()

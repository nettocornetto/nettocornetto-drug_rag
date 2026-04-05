# MSD Vietnam Pharma Sales RAG Demo

Deployable enterprise-style RAG demo for MSD Vietnam field enablement. The project ingests internal documents, chunks them by section and clause, stores dense vectors in Qdrant, layers BM25 sparse retrieval on top, reranks the combined candidates, generates a grounded answer, and scores faithfulness against the retrieved context.

The default Docker path is zero-key and fully self-contained: `docker compose up --build` starts Qdrant, boots the API, ingests five realistic MSD Vietnam sales-rep documents, runs representative field queries, evaluates faithfulness, and writes the demo artifacts into `artifacts/demo_report.json` and `artifacts/demo_report.md`.

## What is included

- FastAPI service with `/api/v1/ingest`, `/api/v1/query`, `/api/v1/documents`, and `/health`
- semantic-aware markdown chunker that respects headings, clauses, and bullet blocks
- hybrid retrieval combining dense similarity search in Qdrant with BM25 sparse scoring
- reranking layer that prioritizes semantic relevance plus lexical and heading overlap
- local grounded answer composer for zero-key demos
- optional OpenAI-backed answer generator via `MSD_RAG_GENERATOR_BACKEND=openai`
- automated faithfulness evaluator that checks whether answer sentences are supported by retrieved context
- five realistic seed documents for MSD Vietnam sales reps
- demo runner that ingests, queries, evaluates, and writes an execution report

## Quick start

1. Change into the project directory.
2. Run `docker compose up --build`.
3. Open [http://localhost:8000/docs](http://localhost:8000/docs) once the API is up.
4. Review `artifacts/demo_report.md` after the seed service finishes.

## Local development

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
uvicorn app.main:app --reload
```

In a second terminal, run the end-to-end demo:

```bash
python -m app.demo.run_demo
```

## Optional hosted LLM mode

If you want the answer generation stage to call a hosted LLM instead of the local grounded generator:

```bash
export OPENAI_API_KEY=your_key
export MSD_RAG_GENERATOR_BACKEND=openai
export MSD_RAG_OPENAI_MODEL=gpt-4o-mini
```

The retrieval, vector store, reranking, and faithfulness evaluation layers remain the same.

## Architecture notes

- Dense retrieval: `fastembed` with `BAAI/bge-small-en-v1.5`
- Vector database: Qdrant
- Sparse retrieval: BM25 over persisted chunk text
- Reranking: weighted context precision scorer over dense, sparse, lexical, and heading signals
- Generation: local grounded composer by default, optional OpenAI chat model
- Evaluation: sentence-level support scoring against retrieved context

## Seed data

Synthetic but realistic MSD Vietnam materials are in `data/seed/`:

- product catalog
- sales compliance guidelines
- HCMC territory playbook
- onboarding handbook
- medical affairs FAQ

These are written so the demo can answer representative rep questions about indications, dosage, compliance, adverse event handling, and territory planning without fabricating unsupported content.

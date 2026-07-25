# Cortex

A fully local, desktop-style personal knowledge engine — Retrieval-Augmented Generation, vector search, and knowledge-graph visualization. Every captured item (PDF, URL, image, or note) becomes one **Knowledge Item**.

See **[Cortex_Technical_Workflow.md](Cortex_Technical_Workflow.md)** for the full design and **[Cortex_Execution_Plan.md](Cortex_Execution_Plan.md)** for the phase-by-phase build order.

**Stack:** Django (single full-stack app, `:8000` — views, templates, ORM, **and** the AI pipeline as imported modules) · PostgreSQL + Qdrant (Docker) · Ollama (local text LLM) · Gemini free API (image understanding) · `all-MiniLM-L6-v2` (embeddings).

> Current state: **Phase 0 — scaffolding only.** No application code yet. The Django project is created in Phase 1.

---

## Prerequisites

- Docker Desktop
- Python 3.11+
- [Ollama](https://ollama.com) running locally with a model pulled (e.g. `ollama pull llama3.1:8b`)
- A Gemini API key (free tier) — only needed for image ingestion

## Setup

```bash
# 1. Configuration
cp .env.example .env        # then fill in GEMINI_API_KEY etc.

# 2. Start the data stores
docker compose up -d        # PostgreSQL :5432 + Qdrant :6333

# 3. Python environment
python -m venv .venv
. .venv/Scripts/activate     # Windows
# source .venv/bin/activate  # macOS/Linux
pip install -r requirements.txt
```

## Run

```bash
python manage.py migrate        # create tables (available from Phase 1)
python manage.py runserver 8000
```

Then open http://localhost:8000

## Layout (single Django project)

```
cortex/            Django project (settings, urls)
core/              the app: models, views, templates, and services/ (the AI pipeline)
  services/        extraction · enrich · embedding · ingestion · retrieval · llm · graph
data/              local files, thumbnails, sample corpus
scripts/           seed / eval / reset (as Django management commands)
```

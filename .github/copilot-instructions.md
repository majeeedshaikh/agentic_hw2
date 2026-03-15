# Copilot Instructions for Assignment2 (RAG in the Wild)

## Big picture (read first)
- This repo is a **course assignment scaffold** for comparing RAG strategies on CRAG data, not a finished app.
- Core flow: JSONL dataset → global retrieval corpus/index → pipeline-specific retrieval strategy → answer generation → accuracy evaluation.
- The assignment requires one shared corpus/index for all pipelines (see `ASSIGNMENT.md`), so avoid per-query or per-pipeline indexes.

## Current architecture and boundaries
- Backend logic is Python under `src/` (data loading, pipelines, evaluation). Frontend is Vite+React under `frontend/`.
- `backend/` exists but is currently empty; if UI/API integration is implemented, place service code there without changing folder names.
- Most Python modules are stubs with required signatures/comments; preserve file/module names because assignment text explicitly requires it.

## Data model conventions (from implemented code)
- `src/data_loader.py` is the only implemented backend module; use it as canonical schema handling.
- `load_examples()` yields dicts with keys: `query`, `answer`, `alt_ans`, `search_results`, plus metadata (`interaction_id`, `domain`, `question_type`).
- `search_results` is normalized to a list; code must tolerate malformed rows.
- `get_passages_for_retrieval(example, use_snippet=True)` currently treats each `page_snippet` as one retrieval unit.

## Pipeline conventions to keep
- Keep pipeline `run(...)` APIs aligned with existing stubs in `src/pipelines/*.py`.
- `rag_fusion.py`, `hyde.py`, `crag.py`, `graph_rag.py` are the four required evaluation pipelines.
- `basic_rag.py`, `multi_query_rag.py`, `rrr.py` exist as optional baselines/helpers; do not remove.
- Use retrieval outputs that include scores where possible (assignment asks for score visibility in evaluation/UI).

## Required files likely to be added
- `ASSIGNMENT.md` references `src/corpus.py`, `src/retrieval.py`, and `src/generation.py`; these are currently missing and are expected implementation points.

## Developer workflows
- Python setup: `pip install -r requirements.txt`
- Frontend setup: `cd frontend && npm install`
- Run evaluation from repo root: `python run_evaluation.py`
- Run frontend from repo root: `cd frontend && npm run dev` (Vite on port 3000)

## External dependency and policy constraints
- API policy in `README.md` and `config/config.example.yaml`: **do not use OpenAI API keys**.
- Use Groq, Gemini free tier, or other free/local LLM providers.
- `config/config.yaml` is local-only; never commit secrets (`.gitignore` already excludes it and `.env`).

## Editing guardrails for agents
- Do not rename/delete required scaffold files or directories listed in `ASSIGNMENT.md`.
- Prefer minimal, assignment-aligned implementations over framework-heavy redesigns.
- Keep paths relative to project root assumptions (e.g., dataset default path in `src/data_loader.py`).
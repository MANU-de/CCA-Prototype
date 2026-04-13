# Cognitive Challenge Agent (CCA) Prototype

A research-oriented cognitive agent that challenges ideas instead of simply answering them.

This project implements a **multi-stage reasoning pipeline** powered by LangGraph, Google Gemini, semantic memory, and live web retrieval. Given a user claim, the system classifies intent, retrieves prior thought context, optionally performs external research, and generates one of three reasoning styles:

- **Socratic questioning** (forces clarification through targeted questions)
- **Devil's advocate** (stress-tests assumptions and risk)
- **Knowledge expansion** (broadens idea-space through cross-domain exploration)

The result is an interactive workspace for intellectual pressure testing, not a generic chatbot.

---

## Why This Exists

Most assistants optimize for fast answers. CCA is designed for a different goal: **higher-quality thinking**.

It introduces friction in a productive way by:
- recalling semantically related prior ideas,
- introducing contradictory evidence where relevant,
- and persisting new thoughts into an evolving memory graph.

This repository is currently an active prototype and is intentionally opinionated and experimental.

---

## System Overview

CCA is split into two runtime surfaces:

- **Backend (`main.py`)**: FastAPI service hosting the LangGraph reasoning workflow and graph endpoints.
- **Frontend (`ui.py`)**: Streamlit interface for dialogue + thought map visualization.

Supporting modules:
- **`memory.py`**: ChromaDB-backed semantic memory with Gemini embeddings.
- **`tools.py`**: Tavily integration for real-time research context.

### Processing Pipeline

1. **Context Retrieval**
   - Embeds current user input.
   - Queries ChromaDB for semantically related prior thoughts.
2. **Intent Detection**
   - LLM classifies input into `exploration`, `adversarial`, or `socratic`.
3. **Conditional Research**
   - For `adversarial` and `socratic`, Tavily search is executed.
   - `exploration` path skips web retrieval.
4. **Reasoning Branch**
   - Routes to one of three cognitive modules:
     - `socratic_reasoner`
     - `devils_advocate`
     - `knowledge_expansion`
5. **Memory Commit**
   - Saves user assertion and metadata into persistent semantic memory.

---

## Architecture (Conceptual)

```text
User Input
   │
   ▼
Context Retriever (Chroma semantic recall)
   │
   ▼
Intent Detector (LLM classification)
   │
   ▼
Research Node (conditional Tavily retrieval)
   │
   ▼
Intent Router ───────────────┬───────────────────────┬───────────────────────┐
                             ▼                       ▼                       ▼
                      Socratic Module        Devil's Advocate       Knowledge Expansion
                             │                       │                       │
                             └───────────────┬───────┴───────────────┬───────┘
                                             ▼
                                      Memory Committer
                                             │
                                             ▼
                                          Response
```

---

## Tech Stack

- **Orchestration:** LangGraph
- **LLM + Embeddings:** Google Gemini (`gemini-3-flash-preview`, `gemini-embedding-001`)
- **API Layer:** FastAPI + Uvicorn
- **Semantic Memory:** ChromaDB (persistent local store)
- **Web Retrieval:** Tavily
- **UI:** Streamlit + streamlit-chat + streamlit-agraph
- **Numerics:** NumPy (semantic edge scoring)

---

## Repository Layout

```text
.
├── main.py            # FastAPI app + LangGraph pipeline
├── ui.py              # Streamlit UI (chat + graph tabs)
├── memory.py          # Chroma persistence + embedding operations
├── tools.py           # Tavily research tool wrapper
├── requirements.txt   # Python dependencies
├── .env               # Local secrets (not for version control)
└── cca_chroma/        # Persistent memory database folder
```

---

## API Contracts

### `POST /chat`

Request:
```json
{ "message": "I believe X because Y" }
```

Response:
```json
{
  "intent": "socratic | adversarial | exploration",
  "response": "<agent output>",
  "context_used": "<retrieved semantic context>",
  "research_used": "Yes | No"
}
```

### `GET /graph`

Returns node/edge payload for thought-map visualization. Edges include:
- **semantic similarity links** (above threshold),
- **sequence links** (conversation chronology).

---

## Local Setup

### 1) Create and activate virtual environment

```bash
python -m venv .venv
source .venv/bin/activate
```

### 2) Install dependencies

```bash
pip install -r requirements.txt
```

### 3) Configure environment variables

Create `.env` with:

```env
GOOGLE_API_KEY=your_google_api_key
TAVILY_API_KEY=your_tavily_api_key
```

### 4) Start backend

```bash
python main.py
```

Backend listens on `http://127.0.0.1:8000` (or `0.0.0.0:8000` when launched directly via Uvicorn in code).

### 5) Start frontend (second terminal)

```bash
streamlit run ui.py
```

---

## Operating Notes

- First runs create `cca_chroma/` for persistent memory state.
- Thought-map rendering is explicitly button-triggered to reduce concurrent DB lock contention during active chat.
- Research is intentionally selective to balance token cost, latency, and signal quality.
- Intent labels and prompts are currently heuristic and expected to evolve.

---

## Prototype Status and Expansion Direction

This is an **active prototype under continuous development**. Current implementation emphasizes architectural clarity over production hardening.

Planned evolution areas:

- stronger intent taxonomy and confidence scoring,
- richer memory schema (source quality, contradiction tracking, confidence metadata),
- observability (node timings, trace IDs, failure analytics),
- safety controls around retrieval and argument generation,
- evaluation harnesses for response quality and reasoning consistency,
- deployment profile (containerization, managed persistence, secrets strategy).

---

## Development Workflow (Recommended)

- Keep backend and frontend running in separate terminals.
- Test `/chat` iteratively with claims that vary by certainty and evidence quality.
- Use `/graph` to inspect memory cohesion and semantic link behavior over time.
- Treat prompt and routing updates as experimental changes; validate with repeated scenario sets.

---

## Disclaimer

CCA is a reasoning aid, not a source of guaranteed truth. External retrieval and model output can contain errors, omissions, or stale claims. Critical decisions should always be validated against primary sources.


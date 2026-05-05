# Memory-Augmented Agent — Week 2 Foundation

Extends Week 1's tool-use agent with **ChromaDB-backed persistent conversation memory**. Same ReAct loop, same tools — now remembers conversations across sessions.

**[→ Deploy to Streamlit Cloud](https://streamlit.io/cloud)** — connect repo, deploy main branch, done in 2 min.

## Stack

| Layer | Technology | Why |
|-------|-----------|-----|
| Orchestration | LangGraph 1.x | Production-grade, checkpointing, ReAct built-in |
| LLM | Ollama qwen3.5:9b | 100% local, private, free |
| Memory | ChromaDB | Persistent vector-backed conversation store |
| Tools | Custom `@tool` | Same 3 tools as Week 1 |

## What Changed from Week 1

- **`ChromaMemory`** class wraps ChromaDB — stores messages per `thread_id`
- **`MemoryAgent`** wrapper — loads history → prepends to context → saves response
- Thread ID selector in both CLI and web UI — switch threads = switch memories

## Tools (unchanged from Week 1)

| Tool | What it does |
|------|-------------|
| `web_search` | DuckDuckGo search, top 5 results |
| `calculator` | Safe arithmetic evaluation |
| `file_read` | Read text files (5000 char limit) |

## Run Locally

```bash
cd ~/Work/revidev/portofolio/02-memory
source .venv/bin/activate
python agent.py          # CLI — prompts for thread_id
streamlit run streamlit_app.py  # Web UI
```

## Deploy to Streamlit Cloud

1. Push this repo to GitHub
2. Go to [streamlit.io/cloud](https://streamlit.io/cloud)
3. Connect your GitHub repo
4. Set secrets (optional):
   - `GROQ_API_KEY` — use Groq instead of local Ollama
   - `OLLAMA_BASE_URL` — custom Ollama endpoint

## Key Decisions

1. **ChromaDB over in-memory dict** — ChromaDB persists across process restarts. Fresh Python process still remembers.
2. **thread_id = collection name** — each conversation thread is an isolated ChromaDB collection. Zero cross-contamination.
3. **Session-level agent, persistent memory** — the LangGraph agent is created per-session (stateless ReAct loop), but ChromaDB holds the conversation state externally. This is the correct separation for production.

## Extend

This agent is the memory layer. Weeks 3–4 extend it further:
- **Week 3:** Add planning (task decomposition) — same memory, visible reasoning steps
- **Week 4:** Add retrieval (RAG) — same memory, grounded in a knowledge base

# Memory-Augmented Agent

A tool-using agent that **remembers conversations across sessions** using ChromaDB as persistent storage. Built on the tool-use agent pattern — same ReAct loop, same tools, now with conversation memory that survives process restarts.

**[→ Deploy to Streamlit Cloud](https://streamlit.io/cloud)**

## What This Project Demonstrates

- **Persistent conversation memory**: How to store and retrieve message history in ChromaDB so the agent remembers prior conversations even after the Python process exits.
- **External vs. in-memory state**: Separating the agent (stateless ReAct loop) from memory (persistent ChromaDB store) — the correct production pattern vs. stuffing history into the context window.
- **Thread-based isolation**: Using `thread_id` as a key to maintain separate conversation histories — enables multi-user or multi-topic deployments from one agent instance.
- **ChromaDB collection strategy**: One collection per thread, collection names sanitized to meet ChromaDB's naming constraints.

## Stack

| Layer | Technology | Why |
|-------|-----------|-----|
| Orchestration | LangGraph 1.x | ReAct loop + checkpointing |
| Memory | ChromaDB | Persistent, serverless, zero-config |
| LLM | Ollama qwen3.5:9b | Local, free |

## What Changed from the Tool-Using Agent

- **`ChromaMemory`**: A class that wraps ChromaDB, treating each `thread_id` as an isolated collection. Messages are stored with role + timestamp metadata.
- **`MemoryAgent`**: A wrapper around the ReAct agent. On every turn: load history → prepend to messages → run agent → save the exchange.
- **Session/agent vs. memory separation**: The LangGraph agent is created fresh each session (stateless), but ChromaDB holds the persistent state externally. This is the key architectural insight — the agent logic and the memory logic should never be coupled.

## Tools (same as Tool-Using Agent)

| Tool | What it does |
|------|-------------|
| `web_search` | Searches DuckDuckGo, returns top 5 results |
| `calculator` | Safe arithmetic, strips non-math characters |
| `file_read` | Reads text files, truncates at 5000 chars |

## Run Locally

```bash
cd ~/Work/revidev/portofolio/02-memory
source .venv/bin/activate
python agent.py          # CLI — prompts for thread_id
streamlit run streamlit_app.py  # Web UI with thread selector
```

## Deploy to Streamlit Cloud

1. Go to [streamlit.io/cloud](https://streamlit.io/cloud)
2. Connect this GitHub repo
3. Set `CHROMA_PERSIST_DIR=/tmp/chromadb` if using ephemeral hosting (Streamlit Cloud wipes `/tmp` on restart — use a persistent path for true memory across sessions)

**Secrets (optional):**
- `GROQ_API_KEY` — use Groq instead of local Ollama
- `OLLAMA_BASE_URL` — point to a remote Ollama instance

## Key Decisions

1. **ChromaDB over in-memory dict**: In-memory resets on every process restart. ChromaDB persists — you can stop the server, restart it, and the agent still remembers.
2. **One collection per `thread_id`**: Each conversation thread is a ChromaDB collection. Switching `thread_id` = switching to a completely isolated memory store. Zero cross-contamination.
3. **Session-level agent, persistent memory**: The ReAct agent is instantiated per-session (stateless). ChromaDB holds all the state. This means you can scale the agent horizontally (multiple processes) while sharing one ChromaDB instance.
4. **Sanitized collection names**: ChromaDB collection names must be alphanumeric + underscores. `thread_id` can be any string, so we hash it modulo 10¹² to get a safe name while keeping it deterministic.

## Project Structure

```
.
├── agent.py           # MemoryAgent factory + CLI
├── memory.py          # ChromaMemory store
├── streamlit_app.py   # Web UI with thread selector
├── requirements.txt   # Python dependencies
└── README.md
```

## Test

```bash
source .venv/bin/activate
python3 -c "
from agent import build_memory_agent

# First session — start a conversation
a, tools = build_memory_agent('my-thread')
print(a.invoke('My name is Rephol.'))
print(a.invoke('What is my name?'))

# Second session — same thread, should remember
a2, _ = build_memory_agent('my-thread')
print('Messages stored:', a2.history_count())  # should be 4
"
```

## Extending

- **Planning**: Add task decomposition — the agent breaks complex queries into visible steps before executing
- **RAG**: Add a knowledge base — ground responses in documents retrieved from a vector store
- **Multi-agent**: Wire this agent as a specialist in a supervisor pattern — the memory becomes shared context across multiple agents

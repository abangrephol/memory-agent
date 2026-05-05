# Memory-Augmented Agent — Week 2 Foundation

## Stack
- LangGraph 1.x (create_react_agent)
- Ollama qwen3.5:9b at localhost:11434
- ChromaDB for persistent conversation memory
- Python 3.13 + venv

## Run
```bash
cd ~/Work/revidev/portofolio/02-memory
source .venv/bin/activate
python agent.py          # CLI mode (prompts for thread_id)
streamlit run streamlit_app.py  # Web UI with thread selector
```

## Key Files
- `agent.py` — MemoryAgent (ChromaDB + ReAct loop)
- `memory.py` — ChromaMemory store (add/get/clear per thread_id)
- `streamlit_app.py` — Web UI with thread selector + history display
- `requirements.txt` — Python dependencies

## Test
```bash
source .venv/bin/activate
python3 -c "
from agent import build_memory_agent
a, t = build_memory_agent('test-thread')
r = a.invoke('What is 17 * 41?')
print(r)
a2, _ = build_memory_agent('test-thread')
print('History count:', a2.history_count())
"
```

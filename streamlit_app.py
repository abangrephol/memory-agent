"""
Streamlit web UI for Memory-Augmented Agent (Week 2)
Adds ChromaDB-backed persistent conversation memory on top of Week 1's tools.
"""

import os
import re
import streamlit as st
from langchain_core.messages import HumanMessage, AIMessage

# ── LLM Config ────────────────────────────────────────────────────────────────

def get_model():
    """Connect to Ollama or Groq based on available secrets."""
    groq_key = os.getenv("GROQ_API_KEY") or st.secrets.get("GROQ_API_KEY")

    if groq_key:
        from langchain_groq import ChatGroq
        return ChatGroq(model="llama-3.3-70b-versatile", api_key=groq_key)

    from langchain_ollama import ChatOllama
    base = os.getenv("OLLAMA_BASE_URL") or st.secrets.get("OLLAMA_BASE_URL", "http://localhost:11434")
    return ChatOllama(model="qwen3.5:9b", base_url=base, temperature=0.3)


def _make_tools():
    """Same 3 tools as Week 1."""
    from ddgs import DDGS
    from langchain_core.tools import tool

    @tool
    def web_search(query: str) -> str:
        """Search the web using DuckDuckGo."""
        with DDGS() as ddgs:
            results = list(ddgs.text(query, max_results=5))
        if not results:
            return "No results found."
        return "\n".join(
            f"- {r['title']}: {r['body']} (URL: {r['href']})"
            for r in results
        )

    @tool
    def calculator(expression: str) -> str:
        """Evaluate a mathematical expression. Only handles safe arithmetic."""
        safe = re.sub(r"[^0-9+\-*/.()% ]", "", expression)
        try:
            result = eval(safe, {"__builtins__": {}}, {})
            return f"{expression} = {result}"
        except Exception as e:
            return f"Error: {e}"

    @tool
    def file_read(path: str) -> str:
        """Read the contents of a text file."""
        try:
            with open(os.path.expanduser(path), "r", encoding="utf-8") as f:
                content = f.read()
            if len(content) > 5000:
                content = content[:5000] + "\n\n[... Truncated at 5000 chars ...]"
            return content
        except Exception as e:
            return f"Error reading {path}: {e}"

    return [web_search, calculator, file_read]


def build_agent_for_model(model):
    from langgraph.prebuilt import create_react_agent
    return create_react_agent(model, _make_tools())


# ── Streamlit UI ─────────────────────────────────────────────────────────────

st.set_page_config(page_title="Memory Agent — Week 2", page_icon="🧠")
st.title("🧠 Memory-Augmented Agent")
st.markdown("**Week 2** — ChromaDB-backed conversation memory. Ask something, come back later, it remembers.")

# Session state
if "thread_id" not in st.session_state:
    st.session_state.thread_id = "default"
if "agent" not in st.session_state:
    st.session_state.agent = None
if "agent_model" not in st.session_state:
    st.session_state.agent_model = None
if "history" not in st.session_state:
    st.session_state.history = []
if "memory_store" not in st.session_state:
    st.session_state.memory_store = None

# Init memory + agent
if st.session_state.memory_store is None:
    import chromadb
    from chromadb.config import Settings

    persist_dir = os.getenv("CHROMA_PERSIST_DIR") or st.secrets.get("CHROMA_PERSIST_DIR", "/tmp/chromadb")
    os.makedirs(persist_dir, exist_ok=True)
    st.session_state.memory_store = chromadb.PersistentClient(path=persist_dir)

if st.session_state.agent_model is None:
    try:
        st.session_state.agent_model = get_model()
        st.session_state.agent = build_agent_for_model(st.session_state.agent_model)
        st.success("Agent ready.")
    except Exception as e:
        st.error(f"LLM connection failed: {e}")

# Thread ID selector
st.sidebar.title("Thread Settings")
thread_id = st.sidebar.text_input("Thread ID", value=st.session_state.thread_id)

if thread_id != st.session_state.thread_id:
    st.session_state.thread_id = thread_id
    st.session_state.history = []
    st.rerun()

# Helper: get collection for thread
def get_thread_collection(thread_id):
    safe_name = f"thread_{abs(hash(thread_id)) % (10**12)}"
    return st.session_state.memory_store.get_or_create_collection(
        name=safe_name,
        metadata={"thread_id": thread_id},
    )

def get_msg_count(thread_id):
    try:
        return get_thread_collection(thread_id).count()
    except Exception:
        return 0

def load_history(thread_id, limit=20):
    col = get_thread_collection(thread_id)
    try:
        results = col.get(limit=limit, include=["documents", "metadatas"])
    except Exception:
        return []
    msgs = []
    for doc, meta in zip(results["documents"], results["metadatas"]):
        if ": " in doc:
            _, content = doc.split(": ", 1)
            msgs.append({"role": meta.get("role", "unknown"), "content": content})
        else:
            msgs.append({"role": meta.get("role", "unknown"), "content": doc})
    return msgs

def save_messages(thread_id, messages):
    import datetime
    col = get_thread_collection(thread_id)
    ids, docs, metas = [], [], []
    for i, msg in enumerate(messages):
        ts = datetime.datetime.now().timestamp()
        msg_id = f"{thread_id}_{ts:.0f}_{i}"
        ids.append(msg_id)
        docs.append(f"{msg['role']}: {msg['content']}")
        metas.append({"role": msg["role"], "timestamp": datetime.datetime.now().isoformat()})
    if ids:
        col.add(ids=ids, documents=docs, metadatas=metas)

# Sidebar stats
msg_count = get_msg_count(st.session_state.thread_id)
st.sidebar.markdown(f"**Messages stored:** {msg_count}")

if st.sidebar.button("🗑️ Clear thread memory"):
    col = get_thread_collection(st.session_state.thread_id)
    all_items = col.get(include=["ids"])
    if all_items["ids"]:
        col.delete(ids=all_items["ids"])
    st.session_state.history = []
    st.rerun()

# Chat history display
for msg in st.session_state.history:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# Input
if prompt := st.chat_input("Ask me anything..."):
    st.session_state.history.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                # Load history + prepend
                history = load_history(st.session_state.thread_id, limit=20)
                messages = []
                for msg in history:
                    if msg["role"] == "user":
                        messages.append(HumanMessage(content=msg["content"]))
                    elif msg["role"] == "assistant":
                        messages.append(AIMessage(content=msg["content"]))
                messages.append(HumanMessage(content=prompt))

                # Run agent
                response = st.session_state.agent.invoke(
                    {"messages": messages},
                    config={"configurable": {"thread_id": st.session_state.thread_id}},
                )
                answer = response["messages"][-1].content
                st.markdown(answer)

                # Save to ChromaDB
                save_messages(
                    st.session_state.thread_id,
                    [{"role": "user", "content": prompt}, {"role": "assistant", "content": answer}],
                )
                st.session_state.history.append({"role": "assistant", "content": answer})
            except Exception as e:
                err = f"Error: {e}"
                st.error(err)
                st.session_state.history.append({"role": "assistant", "content": err})

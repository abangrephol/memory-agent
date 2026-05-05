"""
Week 2: Memory-Augmented Agent — Extends Week 1 tool-use agent with ChromaDB persistence.
Built on: ~/Work/revidev/portofolio/02-memory/

Same ReAct loop as Week 1, but now remembers conversations across sessions.

Stack:
- LangGraph 1.x (create_react_agent)
- Ollama (qwen3.5:9b) — local, private, free
- ChromaDB — persistent conversation history
- 3 tools: web_search, calculator, file_read

Run:
  source .venv/bin/activate
  python agent.py
"""

import os
import re
from langchain_core.messages import HumanMessage, AIMessage
from langchain_ollama import ChatOllama
from langgraph.prebuilt import create_react_agent

from memory import ChromaMemory

# ─── TOOLS (same as Week 1) ──────────────────────────────────────────────────

def _make_tools():
    from ddgs import DDGS
    from langchain_core.tools import tool

    @tool
    def web_search(query: str) -> str:
        """Search the web using DuckDuckGo. Use for factual queries, current events, or anything requiring up-to-date information."""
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
        """Read the contents of a text file. Returns full content or an error message."""
        try:
            with open(os.path.expanduser(path), "r", encoding="utf-8") as f:
                content = f.read()
            if len(content) > 5000:
                content = content[:5000] + f"\n\n[... Truncated at 5000 chars. Full: {len(content)} chars ...]"
            return content
        except Exception as e:
            return f"Error reading {path}: {e}"

    return [web_search, calculator, file_read]

# ─── MEMORY AGENT ─────────────────────────────────────────────────────────────

def build_memory_agent(thread_id: str = "default", persist_dir: str = None):
    """Build a memory-augmented ReAct agent.

    Args:
        thread_id: Unique identifier for this conversation thread.
                   Different thread_ids = different memory stores.
        persist_dir: Where to store ChromaDB data (default: ~/.chromadb/memory)
    """
    memory = ChromaMemory(persist_dir=persist_dir)
    model = ChatOllama(
        model="qwen3.5:9b",
        base_url="http://localhost:11434",
        temperature=0.3,
    )
    tools = _make_tools()
    agent = create_react_agent(model, tools)

    return MemoryAgent(agent, memory, thread_id), tools


class MemoryAgent:
    """Wrapper that adds persistent ChromaDB memory to a ReAct agent."""

    def __init__(self, agent, memory: ChromaMemory, thread_id: str):
        self.agent = agent
        self.memory = memory
        self.thread_id = thread_id

    def invoke(self, user_message: str) -> str:
        """Run one turn: load history → prepend to context → agent → save response."""
        # 1. Load prior history
        history = self.memory.get_history(self.thread_id, limit=20)

        # 2. Build message list with history preprended
        messages = []
        for msg in history:
            role = msg["role"]
            if role == "user":
                messages.append(HumanMessage(content=msg["content"]))
            elif role == "assistant":
                messages.append(AIMessage(content=msg["content"]))

        # 3. Add current user message
        messages.append(HumanMessage(content=user_message))

        # 4. Run agent
        response = self.agent.invoke(
            {"messages": messages},
            config={"configurable": {"thread_id": self.thread_id}},
        )

        # 5. Save exchange to memory
        self.memory.add_messages(
            self.thread_id,
            [
                {"role": "user", "content": user_message},
                {"role": "assistant", "content": response["messages"][-1].content},
            ],
        )

        return response["messages"][-1].content

    def clear_history(self):
        """Wipe memory for current thread_id."""
        self.memory.clear(self.thread_id)

    def history_count(self) -> int:
        return self.memory.count(self.thread_id)


# ─── CLI ─────────────────────────────────────────────────────────────────────

def main():
    print("=" * 60)
    print("Memory-Augmented Agent — Week 2")
    print("Model: Ollama qwen3.5:9b | Memory: ChromaDB | Tools: web_search, calculator, file_read")
    print("Type 'exit' to quit | 'clear' to wipe memory | 'threads' to list threads")
    print("=" * 60)

    thread_id = input("\nThread ID [default]: ").strip() or "default"
    agent, tools = build_memory_agent(thread_id=thread_id)
    print(f"Tools loaded: {[t.name for t in tools]}")
    print(f"Memory loaded. Prior messages: {agent.history_count()}")

    while True:
        user = input("\nYou: ").strip()
        if user.lower() in ("exit", "quit"):
            print("Goodbye!")
            break
        if user.lower() == "clear":
            agent.clear_history()
            print("Memory cleared.")
            continue

        print("\nAgent thinking...")
        response = agent.invoke(user)
        print(f"\nAgent: {response}")
        print(f"[{agent.history_count()} messages in this thread]")


if __name__ == "__main__":
    main()

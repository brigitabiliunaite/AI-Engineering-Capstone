# tools.py  –  5 LangChain tools for the Schema Therapy Agent
#
# Tool 1: retrieve_from_books  — Agentic RAG (agent decides when to search books)
# Tool 2: find_technique        — Focused exercise generation from book excerpts
# Tool 3: search_memory         — Cross-session memory search
# Tool 4: save_session          — Session persistence with AI summary
# Tool 5: get_affirmation       — External API call (zenquotes.io)

import json
import os
from datetime import datetime
from pathlib import Path

import backoff
import requests
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_chroma import Chroma
from openai import RateLimitError, APIConnectionError
from pydantic import BaseModel, Field

SESSIONS_DIR     = Path("data/sessions")
MEMORY_DB_PATH   = "data/memory_vectorstore"
VECTORSTORE_PATH = "data/vectorstore"

SESSIONS_DIR.mkdir(parents=True, exist_ok=True)


# ── Shared helpers ────────────────────────────────────────────────────────────

@backoff.on_exception(backoff.expo, (RateLimitError, APIConnectionError), max_tries=4)
def _call_llm_with_backoff(llm_instance, messages):
    """Invoke LLM with exponential backoff on transient errors."""
    return llm_instance.invoke(messages)


def _get_memory_store() -> Chroma:
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
    return Chroma(
        collection_name="session_memory",
        embedding_function=embeddings,
        persist_directory=MEMORY_DB_PATH,
    )


# ── Pydantic input schemas ───────────────────────────────────────────────────

class RetrieveFromBooksInput(BaseModel):
    query: str = Field(
        description="Search query describing what to look up in the schema therapy books.",
        max_length=500,
    )

class FindTechniqueInput(BaseModel):
    situation: str = Field(
        description="Brief description of what the client is experiencing.",
        max_length=500,
    )

class SearchMemoryInput(BaseModel):
    query: str = Field(
        description="Short description of what you are looking for in past sessions.",
        max_length=500,
    )

class SaveSessionInput(BaseModel):
    reason: str = Field(
        description="Brief reason for saving (e.g. 'user said goodbye', 'session complete').",
        max_length=200,
    )

class GetAffirmationInput(BaseModel):
    theme: str = Field(
        description="Emotional theme to address (e.g. 'self-worth', 'resilience', 'letting go').",
        max_length=200,
    )


# ── Tool 1: retrieve_from_books (Agentic RAG) ────────────────────────────────

@tool(args_schema=RetrieveFromBooksInput)
def retrieve_from_books(query: str) -> str:
    """Search the indexed schema therapy textbooks for relevant passages.

    USE FOR:
    - Educational/factual questions ("what is X schema", "list the modes", "kokios yra schemos")
    - Grounding clinical claims when the user describes emotional patterns
    - Building self-assessment statements when guiding diagnostic exploration
    - Any time you need authoritative content from Young, Klosko, Farrell, Shaw, Reiss, or Skeen

    SKIP FOR:
    - Greetings, acknowledgements ("hi", "thanks", "ok")
    - Direct follow-ups where you already have the relevant context

    May be called more than once per turn with different queries if the first round is insufficient."""
    from rag import advanced_retrieve, book_is_loaded

    if not book_is_loaded():
        return "No books are indexed yet. Add PDFs to data/books/ and restart."

    docs, query_variants = advanced_retrieve(query, k=6)

    if not docs:
        return f"No relevant passages found for: {query}"

    passages = []
    for doc in docs:
        page = doc.metadata.get("page", "?")
        book = doc.metadata.get("source_book", doc.metadata.get("source", "book"))
        passages.append(f"[{book} p.{page}] {doc.page_content}")

    header = f"Found {len(passages)} relevant passages (search variants: {query_variants}):\n\n"
    return header + "\n\n---\n\n".join(passages)


# ── Tool 2: find_technique ────────────────────────────────────────────────────

@tool(args_schema=FindTechniqueInput)
def find_technique(situation: str) -> str:
    """Return a practical exercise, technique, OR a diagnostic instrument from the books.

    USE FOR:
    - Practical exercises / coping techniques the user explicitly asked for
    - Questionnaires, tests, or diagnostic tools (YSQ, Schema Mode Inventory, "klausimynas", "testas")
    - Step-by-step practices grounded in the textbooks

    DO NOT USE AS THE FIRST RESPONSE to an emotional disclosure — understand first, then offer.

    The tool itself decides format: short conversational steps for exercises, full structured
    presentation (all items + scoring) for questionnaires/tests.

    Input: brief description of what the client is experiencing or asked for."""
    if not os.path.exists(VECTORSTORE_PATH) or not os.listdir(VECTORSTORE_PATH):
        return "No books are indexed yet. Add PDFs to data/books/ and restart."

    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
    book_store = Chroma(
        collection_name="book_knowledge",
        embedding_function=embeddings,
        persist_directory=VECTORSTORE_PATH,
    )

    results = book_store.similarity_search(
        f"exercise technique coping strategy for: {situation}", k=4
    )

    if not results:
        return "No specific technique found in the books for this situation."

    from prompts import load_prompts
    prompts = load_prompts()

    context = "\n\n---\n\n".join(doc.page_content for doc in results)
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.3, request_timeout=30)
    prompt = prompts["find_technique_prompt"].format(situation=situation, context=context)
    response = _call_llm_with_backoff(llm, prompt)

    # Include source info
    sources = []
    for doc in results:
        book = doc.metadata.get("source_book", "book")
        page = doc.metadata.get("page", "?")
        sources.append(f"{book} p.{page}")

    return f"{response.content}\n\n(Sources: {', '.join(sources)})"


# ── Tool 3: search_memory ────────────────────────────────────────────────────

@tool(args_schema=SearchMemoryInput)
def search_memory(query: str) -> str:
    """Search past saved therapy session notes for cross-session context.

    USE ONLY when the user explicitly references the past:
    - English: "remember", "last time", "before", "previous session", "you said earlier"
    - Lithuanian: "prisimeni", "praėjusį kartą", "anksčiau", "praeitą sesiją"

    DO NOT call this for the current session's history — the agent already has that.
    DO NOT call this on first user message unless the user references the past.

    CRITICAL: when using results, ONLY state facts that appear EXACTLY in the returned text.
    If asked for specific details (a quote, a name) you cannot find verbatim, say
    "I can see we discussed [topic] but I don't have the exact details in my notes."
    NEVER invent or reconstruct past conversation content."""
    try:
        memory_store = _get_memory_store()
        results = memory_store.similarity_search(query, k=8)
    except Exception:
        return "No past sessions found yet."

    if not results:
        return "No relevant past session notes found on this topic."

    parts = [
        "**Relevant memories from past sessions:**\n",
        "IMPORTANT: Only state facts that appear EXACTLY in the text below. "
        "If the user asks about something specific (like quotes, names, details) "
        "and you cannot find it in this text, say 'I can see we discussed [topic] "
        "but I don't have the exact details in my notes.' NEVER invent or guess "
        "details that are not written below.\n",
    ]
    for i, doc in enumerate(results, 1):
        parts.append(f"**Memory {i}:**\n{doc.page_content}\n")
    return "\n".join(parts)


# ── Tool 4: save_session ─────────────────────────────────────────────────────

@tool(args_schema=SaveSessionInput)
def save_session(reason: str) -> str:
    """Save the current session to disk + embed it into long-term memory for future cross-session retrieval.

    Call when:
    - The user says goodbye, "let's end here", "save this", "išsaugok"
    - The conversation has reached a natural close
    - The user explicitly clicks the Save & End sidebar button (the button calls this directly)

    Generates an AI summary, key themes, and a session title. Stores everything as JSON +
    embeds chunks for later semantic retrieval via search_memory.

    Input: a brief reason for saving (e.g. "user said goodbye", "session complete")."""
    import streamlit as st

    messages = st.session_state.get("messages", [])
    if not messages:
        return "Nothing to save — the conversation is empty."

    # Build conversation text from session state
    real_msgs = [
        m for m in messages
        if m.get("content") and not (
            m["role"] == "assistant"
            and "I'm glad you're here" in m.get("content", "")
        )
    ]
    if not real_msgs:
        return "Nothing meaningful to save yet."

    conversation = "\n".join(
        f"{'Client' if m['role'] == 'user' else 'Therapist'}: {m['content']}"
        for m in real_msgs
    )

    from prompts import load_prompts
    prompts = load_prompts()

    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.3, request_timeout=30)
    prompt = prompts["session_summary_prompt"].format(conversation=conversation[:6000])
    response = _call_llm_with_backoff(llm, prompt)
    raw = response.content.strip()

    # Strip markdown fences if model wraps JSON
    if raw.startswith("```"):
        raw = raw.split("```")[1]
        if raw.startswith("json"):
            raw = raw[4:]
    raw = raw.strip()

    try:
        notes = json.loads(raw)
    except json.JSONDecodeError:
        notes = {
            "title": f"Session {datetime.now().strftime('%Y-%m-%d')}",
            "summary": raw[:500],
            "key_themes": [],
        }

    # Save to JSON file
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    safe_title = "".join(c if c.isalnum() or c in " _-" else "" for c in notes["title"])[:50]
    filepath = SESSIONS_DIR / f"{timestamp}_{safe_title}.json"
    filepath.write_text(json.dumps({
        "timestamp":    timestamp,
        "title":        notes["title"],
        "summary":      notes["summary"],
        "key_themes":   notes["key_themes"],
        "conversation": conversation,
    }, ensure_ascii=False, indent=2))

    # Embed into memory vectorstore for cross-session retrieval
    memory_store = _get_memory_store()
    session_date = datetime.now().strftime('%B %d, %Y')
    summary_text = (
        f"Session: {notes['title']}\n"
        f"Date: {session_date}\n"
        f"Summary: {notes['summary']}\n"
        f"Themes: {', '.join(notes['key_themes'])}"
    )
    # Smaller chunks (800 chars) so details like quotes, names, etc. stay intact
    chunk_size = 800
    conv_chunks = [conversation[i:i + chunk_size] for i in range(0, len(conversation), chunk_size)]
    # Prepend date and title to each chunk so search can find by date
    all_texts = [summary_text] + [
        f"[Session: {notes['title']} | Date: {session_date}]\n{chunk}"
        for chunk in conv_chunks
    ]
    all_meta = [{"timestamp": timestamp, "title": notes["title"], "type": "summary"}] + [
        {"timestamp": timestamp, "title": notes["title"], "type": "full_text", "chunk": i}
        for i in range(len(conv_chunks))
    ]
    memory_store.add_texts(texts=all_texts, metadatas=all_meta)

    st.session_state.session_saved = True

    return (
        f"Session saved as \"{notes['title']}\"\n\n"
        f"Summary: {notes['summary']}\n\n"
        f"Themes: {', '.join(notes['key_themes'])}"
    )


# ── Tool 5: get_affirmation (External API) ───────────────────────────────────

def _pick_relevant_quote(quotes: list, theme: str) -> dict | None:
    """Ask a small LLM to pick the quote most relevant to the theme.
    Returns None if picking fails or theme is empty — caller falls back to random."""
    if not theme or not theme.strip() or not quotes:
        return None

    # Limit to first 30 quotes to keep prompt short and cheap
    candidates = quotes[:30]
    numbered = "\n".join(
        f"{i}. \"{q.get('q', '')[:140]}\" — {q.get('a', 'Unknown')}"
        for i, q in enumerate(candidates)
    )
    prompt = (
        f"You are picking one inspirational quote for someone who is reflecting on "
        f"or struggling with: {theme}\n\n"
        f"From the list below, choose the ONE quote most emotionally relevant to "
        f"that theme. Return ONLY a single number (0-{len(candidates) - 1}), nothing else.\n\n"
        f"{numbered}"
    )
    try:
        llm = ChatOpenAI(model="gpt-4o-mini", temperature=0, request_timeout=15)
        resp = _call_llm_with_backoff(llm, prompt)
        # Extract first integer from response
        import re as _re
        match = _re.search(r"\d+", resp.content or "")
        if match:
            idx = int(match.group())
            if 0 <= idx < len(candidates):
                return candidates[idx]
    except Exception:
        return None
    return None


@tool(args_schema=GetAffirmationInput)
def get_affirmation(theme: str) -> str:
    """Fetch an external inspirational quote (zenquotes.io API) for therapeutic encouragement.

    Call when the user is clearly discouraged, overwhelmed, or explicitly asks for
    motivational content. AT MOST ONCE per conversation — overuse feels hollow.

    DO NOT call this in place of empathic listening. If the user is sharing pain,
    listen first; only offer a quote if it would genuinely add something or if asked.

    Input: a SPECIFIC theme drawn from the conversation (e.g. "fear of abandonment",
    "self-worth", "letting go", "perfectionism"). Vague inputs like "general" or
    "life" produce poor matches — use the actual emotional theme being discussed."""
    # Step 1: try the batch endpoint and pick a theme-relevant quote
    try:
        resp = requests.get("https://zenquotes.io/api/quotes", timeout=10)
        resp.raise_for_status()
        data = resp.json()
        if data and isinstance(data, list) and len(data) > 0:
            # Try to pick a relevant quote for the theme
            relevant = _pick_relevant_quote(data, theme)
            if relevant:
                return (
                    f"\"{relevant['q']}\" — {relevant['a']}\n\n"
                    f"(Source: zenquotes.io — selected for the theme of {theme})\n\n"
                    f"Reflect on how this connects to what you've been sharing."
                )
            # No theme or picking failed — pick random from batch
            import random
            quote = random.choice(data)
            return (
                f"\"{quote['q']}\" — {quote['a']}\n\n"
                f"(Source: zenquotes.io — a curated collection of inspirational quotes)\n\n"
                f"Reflect on how this might connect to your experience."
            )
    except Exception:
        pass

    # Step 2: fallback to /random if batch endpoint fails
    try:
        resp = requests.get("https://zenquotes.io/api/random", timeout=10)
        resp.raise_for_status()
        data = resp.json()
        if data and isinstance(data, list) and len(data) > 0:
            quote = data[0]
            return (
                f"\"{quote['q']}\" — {quote['a']}\n\n"
                f"(Source: zenquotes.io — a curated collection of inspirational quotes)\n\n"
                f"Reflect on how this connects to your experience."
            )
    except Exception:
        pass

    # Step 3: offline fallback if API is unreachable
    return (
        f"Take a moment to breathe. Remember: your schemas don't define you. "
        f"You are learning new patterns around {theme}, and that takes courage. "
        f"Every time you notice a schema at work, you are already making progress."
    )


# ── All tools list (for dynamic toggling in the UI) ──────────────────────────

ALL_TOOLS = {
    "retrieve_from_books": retrieve_from_books,
    "find_technique":      find_technique,
    "search_memory":       search_memory,
    "save_session":        save_session,
    "get_affirmation":     get_affirmation,
}

TOOL_DESCRIPTIONS = {
    "retrieve_from_books": "Search therapy books",
    "find_technique":      "Find exercises",
    "search_memory":       "Search past sessions",
    "save_session":        "Save session",
    "get_affirmation":     "Inspirational quotes",
}

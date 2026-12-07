"""Explicit Streamlit st.session_state lifecycle & Task 4/.env credential management."""

from __future__ import annotations

import json
import os
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

import streamlit as st
from dotenv import load_dotenv

from rag_engine import (
    ENV_FILE_PATH,
    StreamingDocumentRAG,
    VECTOR_STORE_DIR,
    is_configured_secret,
)
from sample_builder import ensure_sample_pdf

BASE_DIR = Path(__file__).resolve().parent
SAMPLES_DIR = BASE_DIR / "samples"


def get_provider_status() -> dict[str, bool]:
    return {
        "gemini": is_configured_secret(os.getenv("GEMINI_API_KEY"))
        or is_configured_secret(os.getenv("GOOGLE_API_KEY")),
        "openai": is_configured_secret(os.getenv("OPENAI_API_KEY")),
        "tavily": is_configured_secret(os.getenv("TAVILY_API_KEY")),
        "local": True,
    }


def save_env_keys(
    gemini_api_key: Optional[str] = None,
    openai_api_key: Optional[str] = None,
    tavily_api_key: Optional[str] = None,
) -> dict[str, bool]:
    """Persist API keys strictly into Task 4/.env and reload environment."""
    existing: dict[str, str] = {}
    if ENV_FILE_PATH.exists():
        for raw_line in ENV_FILE_PATH.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            existing[k.strip()] = v.strip()

    def _apply(name: str, val: Optional[str]) -> None:
        if val is None:
            return
        cleaned = val.replace("\r", "").replace("\n", "").strip()
        if cleaned:
            existing[name] = cleaned
            os.environ[name] = cleaned
        else:
            existing.pop(name, None)
            os.environ.pop(name, None)

    _apply("GEMINI_API_KEY", gemini_api_key)
    _apply("OPENAI_API_KEY", openai_api_key)
    _apply("TAVILY_API_KEY", tavily_api_key)

    lines = [
        "# Optional API keys for Task 4 Streaming LangChain RAG + ReAct Agent UI",
        f"GEMINI_API_KEY={existing.get('GEMINI_API_KEY', '')}",
        f"OPENAI_API_KEY={existing.get('OPENAI_API_KEY', '')}",
        f"TAVILY_API_KEY={existing.get('TAVILY_API_KEY', '')}",
    ]
    ENV_FILE_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
    load_dotenv(dotenv_path=ENV_FILE_PATH, override=True)
    return get_provider_status()


def _load_default_samples_if_empty(rag: StreamingDocumentRAG) -> None:
    """Ensure Task 4 sample PDF exists and load sample docs if vector store is empty."""
    sample_pdf = ensure_sample_pdf(SAMPLES_DIR / "customer_sla_handbook.pdf")
    sample_faq = SAMPLES_DIR / "customer_billing_faq.txt"
    if rag.stats()["chunk_count"] == 0:
        paths = [p for p in (sample_pdf, sample_faq) if p.exists()]
        if paths:
            rag.ingest_paths(paths, chunk_size=500, chunk_overlap=100)


def init_session_state() -> None:
    """Initialize all st.session_state keys cleanly and deterministically."""
    if "session_id" not in st.session_state:
        st.session_state.session_id = f"sess-{uuid.uuid4().hex[:8]}"
    if "created_at" not in st.session_state:
        st.session_state.created_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "pipeline_mode" not in st.session_state:
        st.session_state.pipeline_mode = "Hybrid Auto (RAG + Agent)"
    if "provider" not in st.session_state:
        st.session_state.provider = "local"
    if "top_k" not in st.session_state:
        st.session_state.top_k = 4
    if "stream_delay" not in st.session_state:
        st.session_state.stream_delay = 0.015
    if "pending_prompt" not in st.session_state:
        st.session_state.pending_prompt = None
    if "rag_engine" not in st.session_state:
        rag = StreamingDocumentRAG(storage_dir=VECTOR_STORE_DIR)
        _load_default_samples_if_empty(rag)
        st.session_state.rag_engine = rag


def clear_chat_history() -> None:
    """Clear conversation messages while retaining indexed documents and settings."""
    st.session_state.messages = []
    st.session_state.pending_prompt = None


def start_new_session() -> None:
    """Reset conversation history and mint a new session identifier."""
    clear_chat_history()
    st.session_state.session_id = f"sess-{uuid.uuid4().hex[:8]}"
    st.session_state.created_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def reload_sample_documents() -> dict[str, Any]:
    rag: StreamingDocumentRAG = st.session_state.rag_engine
    sample_pdf = ensure_sample_pdf(SAMPLES_DIR / "customer_sla_handbook.pdf")
    sample_faq = SAMPLES_DIR / "customer_billing_faq.txt"
    rag.clear_index()
    return rag.ingest_paths([sample_pdf, sample_faq], chunk_size=500, chunk_overlap=100)


def serialize_chat_markdown() -> str:
    lines = [
        f"# LangChain Conversational AI Transcript",
        f"- **Session ID:** `{st.session_state.session_id}`",
        f"- **Started:** {st.session_state.created_at}",
        f"- **Mode:** {st.session_state.pipeline_mode}",
        "",
    ]
    for msg in st.session_state.messages:
        role_label = "User" if msg["role"] == "user" else "Assistant"
        lines.append(f"## {role_label} ({msg.get('timestamp', '')})")
        lines.append(msg.get("content", ""))
        lines.append("")
    return "\n".join(lines)


def serialize_chat_json() -> str:
    payload = {
        "session_id": st.session_state.session_id,
        "created_at": st.session_state.created_at,
        "pipeline_mode": st.session_state.pipeline_mode,
        "provider": st.session_state.provider,
        "messages": [
            {
                "role": m["role"],
                "content": m["content"],
                "timestamp": m.get("timestamp"),
                "route": m.get("route"),
                "provider": m.get("provider"),
                "tools_used": m.get("tools_used", []),
            }
            for m in st.session_state.messages
        ],
    }
    return json.dumps(payload, indent=2)


def get_session_state_snapshot() -> dict[str, Any]:
    rag: StreamingDocumentRAG = st.session_state.rag_engine
    kb_stats = rag.stats()
    return {
        "session_id": st.session_state.session_id,
        "created_at": st.session_state.created_at,
        "message_count": len(st.session_state.messages),
        "pipeline_mode": st.session_state.pipeline_mode,
        "provider": st.session_state.provider,
        "top_k": st.session_state.top_k,
        "stream_delay_sec": st.session_state.stream_delay,
        "indexed_documents": kb_stats["document_count"],
        "indexed_chunks": kb_stats["chunk_count"],
    }

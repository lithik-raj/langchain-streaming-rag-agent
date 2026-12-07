"""Responsive Streamlit Conversational RAG & ReAct Agent Web UI with Token Streaming."""

from __future__ import annotations

from datetime import datetime
from typing import Any

import streamlit as st

from agent_engine import (
    AgentStep,
    ConversationalOrchestrator,
    list_workspace_files,
)
from rag_engine import CitationPassage, DEFAULT_MODELS, MissingAPIKeyError, RAGError
from session_manager import (
    clear_chat_history,
    get_provider_status,
    get_session_state_snapshot,
    init_session_state,
    reload_sample_documents,
    save_env_keys,
    serialize_chat_json,
    serialize_chat_markdown,
    start_new_session,
)

st.set_page_config(
    page_title="LangChain Streaming RAG & Agent Workspace",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
}

.stApp {
    background-color: #ffffff;
    color: #0f172a;
}

section[data-testid="stSidebar"] {
    background-color: #f8fafc;
    border-right: 1px solid #e2e8f0;
}

.app-header-bar {
    background: #ffffff;
    border: 1px solid #e2e8f0;
    border-radius: 10px;
    padding: 14px 18px;
    margin-bottom: 14px;
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: center;
    gap: 12px;
}

.app-title {
    font-size: 1.25rem;
    font-weight: 700;
    color: #0f172a;
    margin: 0;
    letter-spacing: -0.015em;
}

.app-subtitle {
    font-size: 0.85rem;
    color: #475569;
    margin: 2px 0 0 0;
}

.meta-pill-row {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    align-items: center;
}

.meta-pill {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.74rem;
    background: #f1f5f9;
    color: #334155;
    border: 1px solid #e2e8f0;
    border-radius: 6px;
    padding: 4px 9px;
}

.meta-pill-accent {
    background: #eff6ff;
    color: #1d4ed8;
    border-color: #bfdbfe;
    font-weight: 600;
}

.welcome-card {
    background: #f8fafc;
    border: 1px solid #e2e8f0;
    border-radius: 10px;
    padding: 18px 20px;
    margin-bottom: 14px;
}

.citation-card {
    background: #f8fafc;
    border: 1px solid #e2e8f0;
    border-left: 3px solid #1d4ed8;
    border-radius: 6px;
    padding: 10px 12px;
    margin-bottom: 8px;
    font-size: 0.85rem;
}

.citation-header {
    font-weight: 600;
    color: #0f172a;
    margin-bottom: 4px;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.78rem;
}

.step-card {
    background: #ffffff;
    border: 1px solid #e2e8f0;
    border-radius: 6px;
    padding: 10px 12px;
    margin-bottom: 8px;
    font-size: 0.83rem;
}

.stButton > button {
    border-radius: 7px;
    font-weight: 500;
}
</style>
"""


def _render_citations(citations: list[CitationPassage | dict[str, Any]]) -> None:
    if not citations:
        return
    with st.expander(f"Source Citations ({len(citations)} retrieved passages)", expanded=False):
        for c in citations:
            src = c["source"] if isinstance(c, dict) else c.source
            page = c["page"] if isinstance(c, dict) else c.page
            score = c["score"] if isinstance(c, dict) else c.score
            excerpt = c["excerpt"] if isinstance(c, dict) else c.excerpt
            st.markdown(
                f"""<div class="citation-card">
                    <div class="citation-header">{src} &middot; Page {page} &middot; Similarity {score:.3f}</div>
                    <div style="color:#334155;">{excerpt}</div>
                </div>""",
                unsafe_allow_html=True,
            )


def _render_agent_steps(steps: list[AgentStep | dict[str, Any]], tools_used: list[str]) -> None:
    if not steps:
        return
    tool_label = ", ".join(tools_used) if tools_used else "agent"
    with st.expander(f"Agent Execution Trace ({len(steps)} steps via {tool_label})", expanded=False):
        for s in steps:
            step_no = s["step_number"] if isinstance(s, dict) else s.step_number
            thought = s["thought"] if isinstance(s, dict) else s.thought
            action = s["action"] if isinstance(s, dict) else s.action
            action_input = s["action_input"] if isinstance(s, dict) else s.action_input
            observation = s["observation"] if isinstance(s, dict) else s.observation
            st.markdown(
                f"""<div class="step-card">
                    <div><strong>Step {step_no} &middot; Tool:</strong> <code>{action}</code></div>
                    <div style="color:#475569; margin-top:4px;"><strong>Thought:</strong> {thought}</div>
                    <div style="color:#475569; margin-top:2px;"><strong>Input:</strong> <code>{action_input}</code></div>
                </div>""",
                unsafe_allow_html=True,
            )
            st.code(str(observation)[:800], language="json")


def _render_message_footer(msg: dict[str, Any]) -> None:
    route = msg.get("route")
    model = msg.get("model")
    elapsed_ms = msg.get("elapsed_ms")
    if route or model:
        parts = [p for p in [route, model, f"{elapsed_ms} ms" if elapsed_ms is not None else None] if p]
        st.caption(" | ".join(parts))


def _serialize_citations(citations: list[CitationPassage]) -> list[dict[str, Any]]:
    return [
        {"source": c.source, "page": c.page, "chunk_id": c.chunk_id, "score": c.score, "excerpt": c.excerpt}
        for c in citations
    ]


def _serialize_steps(steps: list[AgentStep]) -> list[dict[str, Any]]:
    return [
        {
            "step_number": s.step_number,
            "thought": s.thought,
            "action": s.action,
            "action_input": s.action_input,
            "observation": s.observation,
        }
        for s in steps
    ]


def render_sidebar() -> None:
    with st.sidebar:
        st.subheader("Workspace Controls")

        # 1. Session Management
        st.markdown("**Session Management**")
        col_clear, col_new = st.columns(2)
        with col_clear:
            if st.button("Clear Chat", use_container_width=True, help="Reset conversation history"):
                clear_chat_history()
                st.rerun()
        with col_new:
            if st.button("New Session", use_container_width=True, help="Clear chat and assign a new session ID"):
                start_new_session()
                st.rerun()

        if st.session_state.messages:
            exp_col1, exp_col2 = st.columns(2)
            with exp_col1:
                st.download_button(
                    "Export .md",
                    data=serialize_chat_markdown(),
                    file_name=f"{st.session_state.session_id}.md",
                    mime="text/markdown",
                    use_container_width=True,
                )
            with exp_col2:
                st.download_button(
                    "Export .json",
                    data=serialize_chat_json(),
                    file_name=f"{st.session_state.session_id}.json",
                    mime="application/json",
                    use_container_width=True,
                )

        with st.expander("Session State Inspector", expanded=False):
            st.json(get_session_state_snapshot())

        st.divider()

        # 2. Pipeline & Streaming Settings
        st.markdown("**LangChain Pipeline & Model**")
        st.session_state.pipeline_mode = st.selectbox(
            "Execution Mode",
            options=[
                "Hybrid Auto (RAG + Agent)",
                "Document RAG (FAISS)",
                "ReAct Multi-Tool Agent",
            ],
            index=[
                "Hybrid Auto (RAG + Agent)",
                "Document RAG (FAISS)",
                "ReAct Multi-Tool Agent",
            ].index(st.session_state.pipeline_mode),
        )

        provider_labels = {
            "local": "Local Grounded Engine (Zero-Key)",
            "gemini": "Google Gemini (gemini-2.5-flash)",
            "openai": "OpenAI (gpt-4o-mini)",
        }
        selected_provider = st.selectbox(
            "LLM Provider",
            options=["local", "gemini", "openai"],
            format_func=lambda k: provider_labels[k],
            index=["local", "gemini", "openai"].index(st.session_state.provider),
        )
        st.session_state.provider = selected_provider

        st.session_state.top_k = st.slider("Retrieved Chunks (top_k)", min_value=1, max_value=8, value=st.session_state.top_k)
        st.session_state.stream_delay = st.slider(
            "Local Token Stream Pacing (sec)",
            min_value=0.0,
            max_value=0.05,
            value=float(st.session_state.stream_delay),
            step=0.005,
        )

        with st.expander("Optional API Keys (.env)", expanded=False):
            status = get_provider_status()
            st.caption(
                f"Configured: Gemini={'Yes' if status['gemini'] else 'No'} | "
                f"OpenAI={'Yes' if status['openai'] else 'No'} | "
                f"Tavily={'Yes' if status['tavily'] else 'No'}"
            )
            g_key = st.text_input("GEMINI_API_KEY", type="password", placeholder="Leave blank to keep unchanged")
            o_key = st.text_input("OPENAI_API_KEY", type="password", placeholder="Leave blank to keep unchanged")
            t_key = st.text_input("TAVILY_API_KEY", type="password", placeholder="Optional for web search")
            if st.button("Save Keys to Task 4/.env", use_container_width=True):
                save_env_keys(
                    gemini_api_key=g_key if g_key else None,
                    openai_api_key=o_key if o_key else None,
                    tavily_api_key=t_key if t_key else None,
                )
                st.success("Saved API keys to Task 4/.env")

        st.divider()

        # 3. Document Knowledge Base
        st.markdown("**RAG Document Knowledge Base**")
        uploaded_files = st.file_uploader(
            "Upload PDF, DOCX, TXT, MD, CSV, or JSON",
            type=["pdf", "docx", "txt", "md", "csv", "json"],
            accept_multiple_files=True,
        )
        if uploaded_files and st.button("Index Uploaded Documents", type="primary", use_container_width=True):
            payload = [(f.name, f.read()) for f in uploaded_files]
            try:
                stats = st.session_state.rag_engine.ingest_bytes(payload)
                st.success(f"Indexed {stats['added_chunks']} chunks across {stats['document_count']} document(s).")
            except Exception as exc:
                st.error(f"Indexing failed: {exc}")

        kb_col1, kb_col2 = st.columns(2)
        with kb_col1:
            if st.button("Load Samples", use_container_width=True):
                stats = reload_sample_documents()
                st.success(f"Loaded {stats['chunk_count']} chunks.")
        with kb_col2:
            if st.button("Clear Index", use_container_width=True):
                st.session_state.rag_engine.clear_index()
                st.info("Vector store cleared.")

        stats = st.session_state.rag_engine.stats()
        st.caption(f"Vector Store: **{stats['document_count']}** docs, **{stats['chunk_count']}** chunks")
        if stats["documents"]:
            with st.expander("Indexed Documents & Workspace Files", expanded=False):
                for doc in stats["documents"]:
                    st.write(f"- `{doc['source']}` (pages: {doc['pages_indexed']})")
                ws_files = list_workspace_files()
                if ws_files:
                    st.markdown("**Agent Workspace Files:**")
                    for wf in ws_files:
                        st.write(f"- `{wf['name']}` ({wf['size_bytes']} B)")


def _handle_prompt(prompt: str) -> None:
    user_msg = {
        "role": "user",
        "content": prompt,
        "timestamp": datetime.now().strftime("%H:%M:%S"),
    }
    st.session_state.messages.append(user_msg)

    with st.chat_message("user"):
        st.markdown(prompt)

    orchestrator = ConversationalOrchestrator(st.session_state.rag_engine)

    with st.chat_message("assistant"):
        status_placeholder = st.status("Processing request...", expanded=False)

        def _update_status(label: str) -> None:
            status_placeholder.update(label=label, state="running")

        try:
            token_iter, meta = orchestrator.run_and_stream(
                prompt,
                mode=st.session_state.pipeline_mode,
                provider=st.session_state.provider,
                chat_history=st.session_state.messages[:-1],
                top_k=st.session_state.top_k,
                stream_delay=float(st.session_state.stream_delay),
                status_callback=_update_status,
            )
            status_placeholder.update(
                label=f"Completed via {meta['route']} ({meta['elapsed_ms']} ms)",
                state="complete",
                expanded=False,
            )
            full_response = st.write_stream(token_iter)
            if not isinstance(full_response, str):
                full_response = "".join(str(x) for x in full_response)

            _render_citations(meta["citations"])
            _render_agent_steps(meta["agent_steps"], meta["tools_used"])
            _render_message_footer(meta)

            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": full_response,
                    "timestamp": datetime.now().strftime("%H:%M:%S"),
                    "route": meta["route"],
                    "provider": meta["provider"],
                    "model": meta["model"],
                    "elapsed_ms": meta["elapsed_ms"],
                    "citations": _serialize_citations(meta["citations"]),
                    "agent_steps": _serialize_steps(meta["agent_steps"]),
                    "tools_used": meta["tools_used"],
                }
            )
        except (MissingAPIKeyError, RAGError, Exception) as exc:
            status_placeholder.update(label="Execution error", state="error", expanded=True)
            error_msg = str(exc)
            st.error(error_msg)
            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": f"Error: {error_msg}",
                    "timestamp": datetime.now().strftime("%H:%M:%S"),
                    "route": st.session_state.pipeline_mode,
                    "provider": st.session_state.provider,
                    "model": DEFAULT_MODELS.get(st.session_state.provider, "local"),
                    "elapsed_ms": 0,
                    "citations": [],
                    "agent_steps": [],
                    "tools_used": [],
                }
            )


def main() -> None:
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)
    init_session_state()
    render_sidebar()

    snap = get_session_state_snapshot()
    st.markdown(
        f"""
        <div class="app-header-bar">
            <div>
                <h1 class="app-title">LangChain Streaming RAG &amp; Agent Workspace</h1>
                <p class="app-subtitle">Real-time token streaming over FAISS RetrievalQA and multi-tool ReAct orchestration</p>
            </div>
            <div class="meta-pill-row">
                <span class="meta-pill meta-pill-accent">{snap['pipeline_mode']}</span>
                <span class="meta-pill">Provider: {snap['provider']}</span>
                <span class="meta-pill">Session: {snap['session_id']}</span>
                <span class="meta-pill">Turns: {snap['message_count']}</span>
                <span class="meta-pill">Chunks: {snap['indexed_chunks']}</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if not st.session_state.messages and not st.session_state.pending_prompt:
        st.markdown(
            """
            <div class="welcome-card">
                <strong>Ready for interactive conversation.</strong> Choose a starter prompt below or type your own question in the chat bar.
                Switch between <em>Hybrid Auto</em>, <em>Document RAG</em>, and <em>ReAct Agent</em> modes at any time in the sidebar.
            </div>
            """,
            unsafe_allow_html=True,
        )
        starters = [
            ("SLA Uptime & Credits", "What is the monthly uptime SLA and service credit schedule for Enterprise Tier?"),
            ("Remaining Project Budget", "Read project_budget.json and calculate remaining budget after spent to date."),
            ("Q4 Regional Sales Revenue", "Read q4_sales_report.csv and calculate total net sales revenue across all regions."),
            ("Vendor Annual License Cost", "Read vendor_pricing_notes.txt and calculate the discounted annual seat license cost for 12 engineers."),
        ]
        cols = st.columns(4)
        for col, (title, prompt_text) in zip(cols, starters):
            with col:
                if st.button(title, use_container_width=True, help=prompt_text):
                    st.session_state.pending_prompt = prompt_text
                    st.rerun()

    # Render full conversation history from st.session_state
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant":
                _render_citations(msg.get("citations", []))
                _render_agent_steps(msg.get("agent_steps", []), msg.get("tools_used", []))
                _render_message_footer(msg)

    # Handle chat input or clicked quick-start prompt
    queued_prompt = st.session_state.pending_prompt
    if queued_prompt:
        st.session_state.pending_prompt = None
        _handle_prompt(queued_prompt)

    user_input = st.chat_input("Ask about indexed documents, calculate workspace metrics, or search the web...")
    if user_input:
        _handle_prompt(user_input)


if __name__ == "__main__":
    main()

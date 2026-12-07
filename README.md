# Task 4: Responsive Streamlit UI for LangChain RAG & Multi-Tool Agent

Interactive browser web application built with **Streamlit**, **Python 3**, and **LangChain (`langchain-core`)** featuring real-time token streaming, persistent chat message history, and clear `st.session_state` management.

## Key Features
- **Streaming Token Output (`st.write_stream`)**: Real-time token streaming across Local Grounded Synthesis, Google Gemini (`stream=True`), and OpenAI SSE streaming.
- **Native Chat Interface (`st.chat_message`, `st.chat_input`)**: Multi-turn conversational UI displaying source page citations and expandable ReAct tool reasoning traces (`Thought -> Action -> Observation`).
- **Clear `st.session_state` Management (`session_manager.py`)**:
  - Dedicated state initialization (`session_id`, `messages`, `rag_engine`, `pipeline_mode`, `provider`, `top_k`, `stream_delay`).
  - One-click **Clear Chat**, **New Session**, **Markdown / JSON Transcript Export**, and a live **Session State Inspector**.
- **Hybrid LangChain Pipeline**:
  - **Document RAG (FAISS)**: Upload PDF, DOCX, TXT, MD, CSV, or JSON files or load built-in customer SLA/billing samples with strict `[Source: <file>, Page <page>]` citations.
  - **ReAct Multi-Tool Agent**: Invokes `@tool` endpoints (`rag_knowledge_search`, `python_calculator`, `local_file_reader`, `web_search`).

## Running Locally
```bash
cd "E:\Datheon(Python+GenAI and Langchain)\Task 4"
pip install -r requirements.txt
streamlit run app.py
```

Open **http://localhost:8501** in your browser.

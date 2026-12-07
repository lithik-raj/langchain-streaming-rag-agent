"""LangChain-core + FAISS Retrieval-Augmented Generation engine with real-time token streaming."""

from __future__ import annotations

import json
import os
import re
import time
import zlib
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import Any, Iterator, Optional

import faiss
import httpx
import numpy as np
from dotenv import load_dotenv
from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.retrievers import BaseRetriever
from langchain_core.runnables import RunnableLambda
from pydantic import ConfigDict

BASE_DIR = Path(__file__).resolve().parent
ENV_FILE_PATH = BASE_DIR / ".env"
VECTOR_STORE_DIR = BASE_DIR / "vector_store"

load_dotenv(dotenv_path=ENV_FILE_PATH, override=False)

DEFAULT_MODELS: dict[str, str] = {
    "gemini": "gemini-2.5-flash",
    "openai": "gpt-4o-mini",
    "local": "faiss-grounded-stream-v1",
}

_PLACEHOLDER_PREFIXES = ("your_", "replace_with", "changeme")


class RAGError(RuntimeError):
    """Base error for RAG indexing or Q&A execution."""


class MissingAPIKeyError(RAGError):
    """Raised when Gemini or OpenAI mode is selected without an API key."""


@dataclass
class CitationPassage:
    source: str
    page: int
    chunk_id: str
    score: float
    excerpt: str


def is_configured_secret(value: Optional[str]) -> bool:
    if not value:
        return False
    cleaned = value.strip()
    if not cleaned:
        return False
    return not cleaned.lower().startswith(_PLACEHOLDER_PREFIXES)


def resolve_api_key(provider: str, explicit_key: Optional[str] = None) -> str:
    """Resolve an API key from explicit input or Task 4/.env / environment variables."""
    if provider == "gemini":
        candidates = (explicit_key, os.getenv("GEMINI_API_KEY"), os.getenv("GOOGLE_API_KEY"))
    else:
        candidates = (explicit_key, os.getenv("OPENAI_API_KEY"))
    for candidate in candidates:
        if is_configured_secret(candidate):
            return (candidate or "").strip()
    env_name = "GEMINI_API_KEY" if provider == "gemini" else "OPENAI_API_KEY"
    raise MissingAPIKeyError(
        f"{provider.title()} API key not configured. Save {env_name} in the sidebar API Settings, "
        "or switch Provider to 'Local Grounded Engine'."
    )


def load_documents_from_bytes(filename: str, content: bytes) -> list[Document]:
    """Load PDF, DOCX, CSV, JSON, or TXT/MD bytes into LangChain Documents."""
    suffix = Path(filename).suffix.lower()
    docs: list[Document] = []

    if suffix == ".pdf":
        from pypdf import PdfReader

        reader = PdfReader(BytesIO(content))
        for page_idx, page in enumerate(reader.pages, start=1):
            text = (page.extract_text() or "").strip()
            if text:
                docs.append(
                    Document(
                        page_content=text,
                        metadata={
                            "source": filename,
                            "page": page_idx,
                            "total_pages": len(reader.pages),
                            "file_type": "pdf",
                        },
                    )
                )
        if not docs:
            raise ValueError(f"PDF '{filename}' has no extractable text.")
        return docs

    if suffix == ".docx":
        from docx import Document as DocxDocument

        docx = DocxDocument(BytesIO(content))
        paragraphs = [p.text.strip() for p in docx.paragraphs if p.text and p.text.strip()]
        full_text = "\n\n".join(paragraphs).strip()
        if not full_text:
            raise ValueError(f"DOCX '{filename}' is empty.")
        return [
            Document(
                page_content=full_text,
                metadata={"source": filename, "page": 1, "total_pages": 1, "file_type": "docx"},
            )
        ]

    text = content.decode("utf-8", errors="replace").strip()
    if not text:
        raise ValueError(f"File '{filename}' is empty.")
    return [
        Document(
            page_content=text,
            metadata={"source": filename, "page": 1, "total_pages": 1, "file_type": suffix.lstrip(".") or "txt"},
        )
    ]


def load_documents_from_path(file_path: str | Path) -> list[Document]:
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Document not found: {path}")
    return load_documents_from_bytes(path.name, path.read_bytes())


class RecursiveCharacterTextSplitter:
    """Recursive text splitter preserving LangChain Document metadata across chunks."""

    def __init__(
        self,
        chunk_size: int = 500,
        chunk_overlap: int = 100,
        separators: Optional[list[str]] = None,
    ) -> None:
        if chunk_size <= 0:
            raise ValueError("chunk_size must be > 0")
        if chunk_overlap < 0 or chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap must be >= 0 and < chunk_size")
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.separators = separators or ["\n\n", "\n", ". ", " ", ""]

    def _split_text_recursive(self, text: str, separators: list[str]) -> list[str]:
        if len(text) <= self.chunk_size:
            return [text] if text.strip() else []
        if not separators:
            step = max(1, self.chunk_size - self.chunk_overlap)
            return [text[i : i + self.chunk_size] for i in range(0, len(text), step)]

        sep = separators[0]
        remaining_seps = separators[1:]
        splits = list(text) if sep == "" else text.split(sep)

        good_splits: list[str] = []
        current_parts: list[str] = []
        current_len = 0
        sep_len = len(sep)

        for piece in splits:
            piece_len = len(piece)
            added_len = piece_len + (sep_len if current_parts else 0)
            if current_len + added_len <= self.chunk_size:
                current_parts.append(piece)
                current_len += added_len
            else:
                if current_parts:
                    merged = sep.join(current_parts).strip()
                    if merged:
                        good_splits.append(merged)
                    overlap_parts: list[str] = []
                    overlap_len = 0
                    for prev in reversed(current_parts):
                        if overlap_len + len(prev) + (sep_len if overlap_parts else 0) <= self.chunk_overlap:
                            overlap_parts.insert(0, prev)
                            overlap_len += len(prev) + (sep_len if len(overlap_parts) > 1 else 0)
                        else:
                            break
                    current_parts = overlap_parts
                    current_len = sum(len(p) for p in current_parts) + max(0, len(current_parts) - 1) * sep_len
                else:
                    current_parts = []
                    current_len = 0

                if piece_len > self.chunk_size and remaining_seps:
                    good_splits.extend(self._split_text_recursive(piece, remaining_seps))
                else:
                    current_parts.append(piece)
                    current_len += piece_len + (sep_len if len(current_parts) > 1 else 0)

        if current_parts:
            merged = sep.join(current_parts).strip()
            if merged:
                good_splits.append(merged)
        return good_splits

    def split_documents(self, documents: list[Document]) -> list[Document]:
        chunks: list[Document] = []
        for doc in documents:
            parts = self._split_text_recursive(doc.page_content, self.separators)
            for local_idx, part in enumerate(parts, start=1):
                meta = dict(doc.metadata)
                meta["chunk_index"] = local_idx
                meta["chunk_id"] = f"{meta.get('source', 'doc')}#p{meta.get('page', 1)}-c{local_idx}"
                chunks.append(Document(page_content=part, metadata=meta))
        return chunks


class LocalHashingEmbeddings(Embeddings):
    """Fast, zero-overhead deterministic L2-normalized dense embeddings via 1-2 gram feature hashing."""

    def __init__(self, dimension: int = 1024) -> None:
        self.dimension = dimension

    def _embed_one(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dimension, dtype="float32")
        tokens = re.findall(r"[a-z0-9]+", text.lower())
        if not tokens:
            return vec
        features = list(tokens) + [f"{tokens[i]}_{tokens[i + 1]}" for i in range(len(tokens) - 1)]
        for feat in features:
            idx = zlib.crc32(feat.encode("utf-8")) % self.dimension
            vec[idx] += 1.0
        norm = float(np.linalg.norm(vec))
        if norm > 0.0:
            vec /= norm
        return vec

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        return [self._embed_one(t).tolist() for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed_one(text).tolist()


class GeminiEmbeddings(Embeddings):
    def __init__(self, api_key: str, model: str = "models/text-embedding-004") -> None:
        self.api_key = api_key
        self.model = model

    def _embed_single(self, text: str, task_type: str) -> list[float]:
        import google.generativeai as genai

        genai.configure(api_key=self.api_key)
        res = genai.embed_content(model=self.model, content=text, task_type=task_type)
        arr = np.asarray(res["embedding"], dtype="float32")
        norm = float(np.linalg.norm(arr))
        if norm > 0:
            arr = arr / norm
        return arr.tolist()

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed_single(t, "retrieval_document") for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed_single(text, "retrieval_query")


class OpenAIEmbeddingsClient(Embeddings):
    def __init__(self, api_key: str, model: str = "text-embedding-3-small") -> None:
        self.api_key = api_key
        self.model = model

    def _embed_batch(self, texts: list[str]) -> list[list[float]]:
        headers = {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}
        with httpx.Client(timeout=60.0) as client:
            resp = client.post(
                "https://api.openai.com/v1/embeddings",
                headers=headers,
                json={"model": self.model, "input": texts},
            )
            if resp.status_code >= 400:
                raise RuntimeError(f"OpenAI Embeddings API error ({resp.status_code}): {resp.text}")
            data = resp.json()["data"]
            vectors: list[list[float]] = []
            for item in sorted(data, key=lambda x: x["index"]):
                arr = np.asarray(item["embedding"], dtype="float32")
                norm = float(np.linalg.norm(arr))
                if norm > 0:
                    arr = arr / norm
                vectors.append(arr.tolist())
            return vectors

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._embed_batch(texts) if texts else []

    def embed_query(self, text: str) -> list[float]:
        return self._embed_batch([text])[0]


class FAISSVectorStore:
    """Persistent FAISS IndexFlatIP vector store scoped to Task 4/vector_store."""

    def __init__(self, storage_dir: Path, embeddings: Embeddings, embedding_backend: str = "local") -> None:
        self.storage_dir = Path(storage_dir)
        self.storage_dir.mkdir(parents=True, exist_ok=True)
        self.embeddings = embeddings
        self.embedding_backend = embedding_backend

        self._index_path = self.storage_dir / "index.faiss"
        self._chunks_path = self.storage_dir / "chunks.json"
        self._meta_path = self.storage_dir / "store_meta.json"

        self.index: Optional[faiss.IndexFlatIP] = None
        self.documents: list[Document] = []
        self.dimension: Optional[int] = None
        self._load_if_exists()

    def _load_if_exists(self) -> None:
        if self._index_path.exists() and self._chunks_path.exists() and self._meta_path.exists():
            meta = json.loads(self._meta_path.read_text(encoding="utf-8"))
            if meta.get("embedding_backend") != self.embedding_backend:
                return
            self.index = faiss.read_index(str(self._index_path))
            self.dimension = meta.get("dimension")
            raw_chunks = json.loads(self._chunks_path.read_text(encoding="utf-8"))
            self.documents = [
                Document(page_content=item["page_content"], metadata=item["metadata"])
                for item in raw_chunks
            ]

    def _persist(self) -> None:
        if self.index is None or self.dimension is None:
            return
        faiss.write_index(self.index, str(self._index_path))
        serializable = [{"page_content": doc.page_content, "metadata": doc.metadata} for doc in self.documents]
        self._chunks_path.write_text(json.dumps(serializable, indent=2), encoding="utf-8")
        self._meta_path.write_text(
            json.dumps(
                {
                    "embedding_backend": self.embedding_backend,
                    "dimension": self.dimension,
                    "chunk_count": len(self.documents),
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    def add_documents(self, docs: list[Document]) -> int:
        if not docs:
            return 0
        texts = [d.page_content for d in docs]
        vectors = np.asarray(self.embeddings.embed_documents(texts), dtype="float32")
        if vectors.ndim != 2 or vectors.shape[0] == 0:
            raise ValueError("Embedding model returned empty vectors.")

        dim = int(vectors.shape[1])
        if self.index is None or self.dimension != dim:
            self.index = faiss.IndexFlatIP(dim)
            self.dimension = dim
            self.documents = []

        self.index.add(vectors)
        self.documents.extend(docs)
        self._persist()
        return len(docs)

    def similarity_search_with_score(self, query: str, k: int = 4) -> list[tuple[Document, float]]:
        if self.index is None or not self.documents:
            return []
        q_vec = np.asarray([self.embeddings.embed_query(query)], dtype="float32")
        top_k = min(max(1, k), len(self.documents))
        scores, indices = self.index.search(q_vec, top_k)

        results: list[tuple[Document, float]] = []
        for score, idx in zip(scores[0], indices[0]):
            if 0 <= idx < len(self.documents):
                results.append((self.documents[idx], float(score)))
        return results

    def clear(self) -> None:
        self.index = None
        self.documents = []
        self.dimension = None
        for path in (self._index_path, self._chunks_path, self._meta_path):
            if path.exists():
                path.unlink()

    def stats(self) -> dict[str, Any]:
        sources = sorted({str(d.metadata.get("source", "unknown")) for d in self.documents})
        pages_by_doc: dict[str, set[int]] = {}
        for d in self.documents:
            src = str(d.metadata.get("source", "unknown"))
            pages_by_doc.setdefault(src, set()).add(int(d.metadata.get("page", 1)))
        return {
            "document_count": len(sources),
            "documents": [{"source": src, "pages_indexed": sorted(pages_by_doc[src])} for src in sources],
            "chunk_count": len(self.documents),
            "dimension": self.dimension or 0,
            "embedding_backend": self.embedding_backend,
        }

    def as_retriever(self, k: int = 4) -> "FAISSRetriever":
        return FAISSRetriever(vector_store=self, k=k)


class FAISSRetriever(BaseRetriever):
    model_config = ConfigDict(arbitrary_types_allowed=True)
    vector_store: FAISSVectorStore
    k: int = 4

    def _get_relevant_documents(self, query: str, *, run_manager: CallbackManagerForRetrieverRun) -> list[Document]:
        pairs = self.vector_store.similarity_search_with_score(query, k=self.k)
        enriched: list[Document] = []
        for doc, score in pairs:
            meta = dict(doc.metadata)
            meta["score"] = round(score, 4)
            enriched.append(Document(page_content=doc.page_content, metadata=meta))
        return enriched


RAG_PROMPT_TEMPLATE = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a helpful, accurate Conversational Document Assistant powered by LangChain & FAISS. "
            "Answer the user's question ONLY using the retrieved document context below and recent conversation history. "
            "Include inline citations in the exact format [Source: <filename>, Page <page>] for factual claims. "
            "If the context does not contain enough information, state clearly: "
            "'I could not find that information in the loaded documents.'",
        ),
        (
            "human",
            "RECENT CONVERSATION:\n{history}\n\nRETRIEVED DOCUMENT CONTEXT:\n{context}\n\nUSER QUESTION:\n{question}\n\nANSWER:",
        ),
    ]
)

_STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "what", "when", "where", "who", "which",
    "how", "many", "much", "do", "does", "did", "can", "could", "for", "of", "to", "in",
    "on", "at", "by", "with", "and", "or", "be", "have", "has", "if", "it", "this", "that",
}


def _tokenize_keywords(text: str) -> set[str]:
    tokens = re.findall(r"[a-z0-9]{2,}", text.lower())
    return {t for t in tokens if t not in _STOPWORDS}


def format_history_window(chat_history: Optional[list[dict[str, Any]]], max_turns: int = 4) -> str:
    if not chat_history:
        return "(No prior messages)"
    recent = chat_history[-(max_turns * 2) :]
    lines: list[str] = []
    for msg in recent:
        role = "User" if msg.get("role") == "user" else "Assistant"
        content = str(msg.get("content", "")).strip()
        if content:
            lines.append(f"{role}: {content[:350]}")
    return "\n".join(lines) if lines else "(No prior messages)"


def _format_context_with_citations(docs: list[Document]) -> str:
    blocks: list[str] = []
    for idx, doc in enumerate(docs, start=1):
        src = doc.metadata.get("source", "document")
        page = doc.metadata.get("page", 1)
        score = doc.metadata.get("score", "")
        score_str = f" | score={score}" if score != "" else ""
        blocks.append(f"[{idx}] Source: {src}, Page {page}{score_str}\n{doc.page_content}")
    return "\n\n---\n\n".join(blocks)


def _local_grounded_synthesize(question: str, docs: list[Document]) -> str:
    """Synthesize a cited answer directly from retrieved FAISS passages."""
    if not docs:
        return "I could not find that information in the loaded documents."

    q_tokens = _tokenize_keywords(question)
    if not q_tokens:
        q_tokens = set(re.findall(r"[a-z0-9]+", question.lower()))

    scored_sentences: list[tuple[float, str, str, int]] = []
    for rank, doc in enumerate(docs):
        src = str(doc.metadata.get("source", "document"))
        page = int(doc.metadata.get("page", 1))
        chunk_score = float(doc.metadata.get("score", 0.0))

        # Keep Q:/A: pairs together so a question match surfaces its corresponding answer
        qa_pairs = re.findall(r"Q:\s*(.+?)\nA:\s*(.+?)(?=\n\s*Q:|\Z)", doc.page_content, flags=re.DOTALL)
        for q_part, a_part in qa_pairs:
            combined_tokens = _tokenize_keywords(f"{q_part} {a_part}")
            overlap = len(q_tokens & combined_tokens)
            if overlap > 0:
                clean_a = " ".join(a_part.split()).strip()
                relevance = overlap / max(1.0, len(q_tokens) ** 0.5) + chunk_score * 0.6 + 0.35 - rank * 0.02
                scored_sentences.append((relevance, clean_a, src, page))

        normalized = re.sub(r"\n(?!\s*(?:\d+\.|-|Q:|A:|Section\b))", " ", doc.page_content)
        raw_segments = re.split(r"(?<=[.!?])\s+|\n+", normalized)
        for seg in raw_segments:
            cleaned = re.sub(r"^A:\s*", "", seg.strip()).strip()
            if len(cleaned) < 15:
                continue
            if re.match(r"^Q:\s*", cleaned):
                continue
            if "===" in cleaned or "---" in cleaned or re.search(r"-\s*Page\s+\d+$", cleaned):
                continue
            seg_tokens = _tokenize_keywords(cleaned)
            overlap = len(q_tokens & seg_tokens)
            if overlap == 0:
                continue
            relevance = overlap / max(1.0, len(q_tokens) ** 0.5) + chunk_score * 0.5 - rank * 0.02
            scored_sentences.append((relevance, cleaned, src, page))

    if not scored_sentences:
        return "I could not find that information in the loaded documents."

    scored_sentences.sort(key=lambda item: item[0], reverse=True)
    if scored_sentences[0][0] < 0.35:
        return "I could not find that information in the loaded documents."

    chosen: list[str] = []
    seen: set[str] = set()
    for _, sentence, src, page in scored_sentences:
        norm_s = sentence.lower()
        if norm_s in seen:
            continue
        seen.add(norm_s)
        chosen.append(f"- {sentence} [Source: {src}, Page {page}]")
        if len(chosen) >= 3:
            break

    return "Based on the indexed knowledge base:\n\n" + "\n".join(chosen)


def stream_text_tokens(text: str, delay_seconds: float = 0.015) -> Iterator[str]:
    """Yield natural word/whitespace chunks for smooth real-time Streamlit token streaming."""
    tokens = re.findall(r"\S+\s*|\n+", text)
    if not tokens:
        yield text
        return
    for tok in tokens:
        yield tok
        if delay_seconds > 0:
            time.sleep(delay_seconds)


def _stream_gemini_prompt(prompt_text: str, model_name: str, api_key: Optional[str]) -> Iterator[str]:
    key = resolve_api_key("gemini", api_key)
    import google.generativeai as genai

    genai.configure(api_key=key)
    model = genai.GenerativeModel(
        model_name=model_name,
        generation_config=genai.GenerationConfig(temperature=0.1),
    )
    response_stream = model.generate_content(prompt_text, stream=True)
    emitted = False
    for chunk in response_stream:
        piece = getattr(chunk, "text", None)
        if piece:
            emitted = True
            yield piece
    if not emitted:
        raise RAGError("Gemini returned an empty streamed response.")


def _stream_openai_prompt(prompt_text: str, model_name: str, api_key: Optional[str]) -> Iterator[str]:
    key = resolve_api_key("openai", api_key)
    headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
    payload = {
        "model": model_name,
        "temperature": 0.1,
        "stream": True,
        "messages": [{"role": "user", "content": prompt_text}],
    }
    with httpx.Client(timeout=60.0) as client:
        with client.stream("POST", "https://api.openai.com/v1/chat/completions", headers=headers, json=payload) as resp:
            if resp.status_code >= 400:
                body = resp.read().decode("utf-8", errors="replace")
                raise RAGError(f"OpenAI API error ({resp.status_code}): {body}")
            for raw_line in resp.iter_lines():
                if not raw_line or not raw_line.startswith("data: "):
                    continue
                data_str = raw_line[6:].strip()
                if data_str == "[DONE]":
                    break
                try:
                    chunk_json = json.loads(data_str)
                    delta = chunk_json["choices"][0].get("delta", {}).get("content")
                    if delta:
                        yield delta
                except Exception:
                    continue


class StreamingDocumentRAG:
    """LangChain LCEL RetrievalQA pipeline with real-time token streaming & citations."""

    def __init__(self, storage_dir: Path = VECTOR_STORE_DIR) -> None:
        self.storage_dir = Path(storage_dir)
        self.embeddings = LocalHashingEmbeddings(dimension=1024)
        self.vector_store = FAISSVectorStore(self.storage_dir, embeddings=self.embeddings, embedding_backend="local")

    def ingest_bytes(
        self,
        files: list[tuple[str, bytes]],
        *,
        chunk_size: int = 500,
        chunk_overlap: int = 100,
        replace_existing: bool = False,
    ) -> dict[str, Any]:
        if not files:
            raise RAGError("No files provided for ingestion.")
        if replace_existing:
            self.vector_store.clear()

        raw_docs: list[Document] = []
        for filename, content in files:
            raw_docs.extend(load_documents_from_bytes(filename, content))

        splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        chunks = splitter.split_documents(raw_docs)
        added = self.vector_store.add_documents(chunks)
        stats = self.vector_store.stats()
        stats["added_chunks"] = added
        stats["pages_loaded"] = len(raw_docs)
        return stats

    def ingest_paths(self, paths: list[Path], *, chunk_size: int = 500, chunk_overlap: int = 100) -> dict[str, Any]:
        files = [(p.name, p.read_bytes()) for p in paths if p.exists()]
        return self.ingest_bytes(files, chunk_size=chunk_size, chunk_overlap=chunk_overlap)

    def clear_index(self) -> dict[str, Any]:
        self.vector_store.clear()
        return self.vector_store.stats()

    def stats(self) -> dict[str, Any]:
        return self.vector_store.stats()

    def retrieve(self, query: str, top_k: int = 4) -> list[CitationPassage]:
        if not self.vector_store.documents:
            return []
        retriever = self.vector_store.as_retriever(k=top_k)
        docs = retriever.invoke(query)
        return [
            CitationPassage(
                source=str(doc.metadata.get("source", "document")),
                page=int(doc.metadata.get("page", 1)),
                chunk_id=str(doc.metadata.get("chunk_id", "")),
                score=float(doc.metadata.get("score", 0.0)),
                excerpt=doc.page_content,
            )
            for doc in docs
        ]

    def prepare_stream(
        self,
        question: str,
        *,
        chat_history: Optional[list[dict[str, Any]]] = None,
        provider: str = "local",
        model: Optional[str] = None,
        api_key: Optional[str] = None,
        top_k: int = 4,
        stream_delay: float = 0.015,
    ) -> tuple[list[CitationPassage], Iterator[str], dict[str, Any]]:
        """Run LCEL retrieval step and return citations + live token stream iterator."""
        cleaned_q = question.strip()
        if not cleaned_q:
            raise RAGError("Please enter a question.")
        if not self.vector_store.documents:
            raise RAGError("No documents are indexed yet. Load the sample docs or upload a file in the sidebar.")

        normalized_provider = provider.strip().lower()
        if normalized_provider not in {"gemini", "openai", "local"}:
            raise ValueError(f"Unsupported provider '{provider}'.")

        resolved_model = (model or "").strip() or DEFAULT_MODELS[normalized_provider]
        retriever = self.vector_store.as_retriever(k=top_k)

        # Follow-up question enrichment using previous user question if query is short/pronoun-heavy
        retrieval_query = cleaned_q
        if chat_history and len(cleaned_q.split()) <= 6:
            prev_users = [m["content"] for m in chat_history if m.get("role") == "user"]
            if prev_users:
                retrieval_query = f"{prev_users[-1]} {cleaned_q}"

        chain_prepare = (
            RunnableLambda(lambda q: {"question": cleaned_q, "docs": retriever.invoke(q)})
            | RunnableLambda(
                lambda data: {
                    "docs": data["docs"],
                    "prompt_text": RAG_PROMPT_TEMPLATE.format_prompt(
                        history=format_history_window(chat_history),
                        context=_format_context_with_citations(data["docs"]),
                        question=data["question"],
                    ).to_string(),
                }
            )
        )
        prepared = chain_prepare.invoke(retrieval_query)
        docs: list[Document] = prepared["docs"]
        prompt_text: str = prepared["prompt_text"]

        citations = [
            CitationPassage(
                source=str(doc.metadata.get("source", "document")),
                page=int(doc.metadata.get("page", 1)),
                chunk_id=str(doc.metadata.get("chunk_id", "")),
                score=float(doc.metadata.get("score", 0.0)),
                excerpt=doc.page_content,
            )
            for doc in docs
        ]

        if normalized_provider == "gemini":
            token_iter = _stream_gemini_prompt(prompt_text, resolved_model, api_key)
        elif normalized_provider == "openai":
            token_iter = _stream_openai_prompt(prompt_text, resolved_model, api_key)
        else:
            answer_text = _local_grounded_synthesize(cleaned_q, docs)
            token_iter = stream_text_tokens(answer_text, delay_seconds=stream_delay)

        meta = {"provider": normalized_provider, "model": resolved_model}
        return citations, token_iter, meta

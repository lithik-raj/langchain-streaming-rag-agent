"""LangChain @tool Multi-Tool ReAct Agent & Hybrid RAG Router with token streaming."""

from __future__ import annotations

import ast
import csv
import io
import json
import math
import operator
import os
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterator, Optional
from urllib.parse import parse_qs, unquote, urlparse

import httpx
from langchain_core.tools import tool

from rag_engine import (
    CitationPassage,
    DEFAULT_MODELS as RAG_DEFAULT_MODELS,
    StreamingDocumentRAG,
    _stream_gemini_prompt,
    _stream_openai_prompt,
    format_history_window,
    resolve_api_key,
    stream_text_tokens,
)

BASE_DIR = Path(__file__).resolve().parent
WORKSPACE_DIR = BASE_DIR / "workspace_files"
WORKSPACE_DIR.mkdir(parents=True, exist_ok=True)


@dataclass
class AgentStep:
    step_number: int
    thought: str
    action: str
    action_input: str
    observation: str


@dataclass
class AgentExecutionResult:
    query: str
    mode: str
    provider: str
    model: str
    steps: list[AgentStep] = field(default_factory=list)
    tools_used: list[str] = field(default_factory=list)
    citations: list[CitationPassage] = field(default_factory=list)
    final_answer: str = ""
    elapsed_ms: int = 0


# ---------------------------------------------------------------------------
# 1. Safe AST Python Calculator Tool
# ---------------------------------------------------------------------------
_ALLOWED_BINOPS: dict[type[ast.AST], Any] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_ALLOWED_UNARYOPS: dict[type[ast.AST], Any] = {ast.UAdd: operator.pos, ast.USub: operator.neg}
_ALLOWED_FUNCS: dict[str, Any] = {
    "abs": abs,
    "round": round,
    "min": min,
    "max": max,
    "sum": sum,
    "pow": pow,
    "sqrt": math.sqrt,
    "log": math.log,
    "log10": math.log10,
    "exp": math.exp,
    "ceil": math.ceil,
    "floor": math.floor,
}
_ALLOWED_CONSTS: dict[str, float] = {"pi": math.pi, "e": math.e}


def _eval_ast_node(node: ast.AST) -> Any:
    if isinstance(node, ast.Expression):
        return _eval_ast_node(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.Name) and node.id in _ALLOWED_CONSTS:
        return _ALLOWED_CONSTS[node.id]
    if isinstance(node, ast.List):
        return [_eval_ast_node(el) for el in node.elts]
    if isinstance(node, ast.Tuple):
        return tuple(_eval_ast_node(el) for el in node.elts)
    if isinstance(node, ast.BinOp) and type(node.op) in _ALLOWED_BINOPS:
        return _ALLOWED_BINOPS[type(node.op)](_eval_ast_node(node.left), _eval_ast_node(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _ALLOWED_UNARYOPS:
        return _ALLOWED_UNARYOPS[type(node.op)](_eval_ast_node(node.operand))
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _ALLOWED_FUNCS:
        return _ALLOWED_FUNCS[node.func.id](*[_eval_ast_node(a) for a in node.args])
    raise ValueError(f"Unsupported expression element: {ast.dump(node)}")


def evaluate_math_expression(expression: str) -> str:
    cleaned = expression.strip()
    if not cleaned:
        raise ValueError("Empty math expression.")
    result = _eval_ast_node(ast.parse(cleaned, mode="eval"))
    if isinstance(result, float):
        result_str = f"{result:.6f}".rstrip("0").rstrip(".") if not result.is_integer() else str(int(result))
    else:
        result_str = str(result)
    return json.dumps({"expression": cleaned, "result": result, "formatted": result_str})


@tool("python_calculator")
def python_calculator_tool(expression: str) -> str:
    """Safely evaluate Python math expressions (+, -, *, /, **, sqrt, round, sum)."""
    try:
        return evaluate_math_expression(expression)
    except Exception as exc:
        return json.dumps({"expression": expression, "error": str(exc)})


# ---------------------------------------------------------------------------
# 2. Local Workspace File Reader (Sandboxed to Task 4/workspace_files)
# ---------------------------------------------------------------------------
def list_workspace_files() -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    for p in sorted(WORKSPACE_DIR.iterdir()):
        if p.is_file():
            items.append({"name": p.name, "size_bytes": p.stat().st_size})
    return items


def read_workspace_file(filename: str) -> str:
    candidate = Path(filename.strip()).name
    if not candidate:
        raise ValueError("Filename cannot be empty.")
    target = (WORKSPACE_DIR / candidate).resolve()
    if target.parent != WORKSPACE_DIR.resolve():
        raise PermissionError("Access restricted to Task 4/workspace_files.")
    if not target.exists():
        available = [f["name"] for f in list_workspace_files()]
        raise FileNotFoundError(f"File '{candidate}' not found. Available: {available}")
    if target.suffix.lower() == ".pdf":
        from pypdf import PdfReader

        reader = PdfReader(str(target))
        content = "\n\n".join((p.extract_text() or "").strip() for p in reader.pages).strip()
    else:
        content = target.read_text(encoding="utf-8", errors="replace").strip()
    return json.dumps({"filename": target.name, "size_bytes": target.stat().st_size, "content": content}, indent=2)


@tool("local_file_reader")
def local_file_reader_tool(filename: str) -> str:
    """Read local workspace files (e.g., 'project_budget.json', 'q4_sales_report.csv', 'vendor_pricing_notes.txt'). Pass 'LIST' to enumerate."""
    try:
        if filename.strip().upper() in {"LIST", "*", "."}:
            return json.dumps({"available_files": list_workspace_files()}, indent=2)
        return read_workspace_file(filename)
    except Exception as exc:
        return json.dumps({"filename": filename, "error": str(exc)})


# ---------------------------------------------------------------------------
# 3. Live Web Search Tool (Tavily or DuckDuckGo)
# ---------------------------------------------------------------------------
def _clean_ddg_href(href: str) -> str:
    if "uddg=" in href:
        qs = parse_qs(urlparse(href).query)
        if "uddg" in qs and qs["uddg"]:
            return unquote(qs["uddg"][0])
    if href.startswith("//"):
        return "https:" + href
    return href


def run_realtime_web_search(query: str, max_results: int = 4) -> str:
    cleaned_q = query.strip()
    if not cleaned_q:
        return json.dumps({"error": "Search query cannot be empty."})

    tavily_key = os.getenv("TAVILY_API_KEY", "").strip()
    if tavily_key and not tavily_key.lower().startswith("your_"):
        try:
            with httpx.Client(timeout=12.0) as client:
                resp = client.post(
                    "https://api.tavily.com/search",
                    json={"api_key": tavily_key, "query": cleaned_q, "max_results": max_results},
                )
                if resp.status_code == 200:
                    results = [
                        {"title": item.get("title", ""), "url": item.get("url", ""), "snippet": item.get("content", "")}
                        for item in resp.json().get("results", [])[:max_results]
                    ]
                    if results:
                        return json.dumps({"engine": "tavily", "query": cleaned_q, "results": results}, indent=2)
        except Exception:
            pass

    results: list[dict[str, str]] = []
    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) Chrome/126.0 Safari/537.36"}
    try:
        with httpx.Client(timeout=10.0, follow_redirects=True, headers=headers) as client:
            resp = client.get("https://html.duckduckgo.com/html/", params={"q": cleaned_q})
            if resp.status_code == 200 and resp.text:
                from lxml import html as lxml_html

                doc = lxml_html.fromstring(resp.text)
                for node in doc.xpath("//div[contains(@class, 'result__body')]")[:max_results]:
                    title_el = node.xpath(".//a[contains(@class, 'result__a')]")
                    snip_el = node.xpath(".//a[contains(@class, 'result__snippet')] | .//div[contains(@class, 'result__snippet')]")
                    if title_el:
                        results.append(
                            {
                                "title": " ".join(title_el[0].text_content().split()),
                                "url": _clean_ddg_href(title_el[0].get("href", "")),
                                "snippet": " ".join(snip_el[0].text_content().split()) if snip_el else "",
                            }
                        )
    except Exception:
        pass

    if not results:
        try:
            with httpx.Client(timeout=8.0, headers=headers) as client:
                ia_resp = client.get(
                    "https://api.duckduckgo.com/",
                    params={"q": cleaned_q, "format": "json", "no_html": "1", "skip_disambig": "1"},
                )
                if ia_resp.status_code == 200:
                    ia = ia_resp.json()
                    if ia.get("AbstractText"):
                        results.append(
                            {
                                "title": ia.get("Heading") or cleaned_q,
                                "url": ia.get("AbstractURL") or "https://duckduckgo.com",
                                "snippet": ia["AbstractText"],
                            }
                        )
        except Exception as exc:
            return json.dumps({"engine": "duckduckgo", "query": cleaned_q, "error": str(exc), "results": []})

    return json.dumps({"engine": "duckduckgo", "query": cleaned_q, "results": results}, indent=2)


@tool("web_search")
def web_search_tool(query: str) -> str:
    """Search the web in real time for facts, releases, or documentation."""
    return run_realtime_web_search(query, max_results=4)


# ---------------------------------------------------------------------------
# ReAct Parser & Prompts
# ---------------------------------------------------------------------------
REACT_SYSTEM_PROMPT = """You are an autonomous LangChain ReAct AI Agent.
Available Tools:
{tool_descriptions}

Recent Conversation History:
{history}

Strictly follow this loop:
Thought: brief reasoning
Action: exact tool name from [{tool_names}]
Action Input: plain string input for the tool
Observation: tool output (system supplied)

When you have the complete answer:
Thought: I now have enough information.
Final Answer: clear, grounded response based on observations.

User Request: {query}

{scratchpad}"""


def _parse_react_output(raw_text: str) -> tuple[str, Optional[str], Optional[str], Optional[str]]:
    text = raw_text.strip()
    final_match = re.search(r"Final Answer\s*:\s*(.+)", text, flags=re.IGNORECASE | re.DOTALL)
    thought_match = re.search(r"Thought\s*:\s*(.+?)(?=\n(?:Action|Final Answer)\s*:|$)", text, flags=re.IGNORECASE | re.DOTALL)
    thought = thought_match.group(1).strip() if thought_match else ""
    if final_match:
        return thought, None, None, final_match.group(1).strip()

    action_match = re.search(r"Action\s*:\s*([^\n]+)", text, flags=re.IGNORECASE)
    input_match = re.search(r"Action Input\s*:\s*(.+?)(?=\nObservation\s*:|$)", text, flags=re.IGNORECASE | re.DOTALL)
    action = action_match.group(1).strip().strip("`") if action_match else None
    action_input = input_match.group(1).strip().strip("`") if input_match else ""
    return thought, action, action_input, None


def _extract_math_expressions(query: str) -> list[str]:
    cleaned = query.replace(",", "")
    candidates = re.findall(
        r"(?:sqrt|round|abs|min|max|sum|pow|log|log10|exp|ceil|floor)?\s*\(?[0-9]+(?:\.[0-9]+)?(?:\s*[\+\-\*/%\^]\s*\(?[0-9]+(?:\.[0-9]+)?\)?)+",
        cleaned,
    )
    valid: list[str] = []
    for cand in candidates:
        expr = cand.strip().replace("^", "**")
        try:
            ast.parse(expr, mode="eval")
            valid.append(expr)
        except Exception:
            continue
    return valid


def _detect_mentioned_files(query: str, available_files: list[str]) -> list[str]:
    q_lower = query.lower()
    found = [fname for fname in available_files if fname.lower() in q_lower]
    if not found:
        if any(k in q_lower for k in ("budget", "spent", "remaining", "reserve")):
            if "project_budget.json" in available_files:
                found.append("project_budget.json")
        if any(k in q_lower for k in ("sales", "q4", "region", "units", "revenue")):
            if "q4_sales_report.csv" in available_files:
                found.append("q4_sales_report.csv")
        if any(k in q_lower for k in ("vendor", "seat", "headcount", "discount", "license", "pricing")):
            if "vendor_pricing_notes.txt" in available_files:
                found.append("vendor_pricing_notes.txt")
    return list(dict.fromkeys(found))


def classify_hybrid_intent(query: str) -> str:
    """Decide whether a query should run Document RAG or the ReAct Multi-Tool Agent."""
    q = query.lower()
    agent_triggers = (
        "calculate", "compute", "budget", "sales", "q4", "vendor", "pricing",
        "workspace", "project_budget", "csv", "json", "search web", "duckduckgo",
        "latest news", "current weather", "stock price", "multiply", "divide", "percentage",
    )
    if any(tok in q for tok in agent_triggers) or _extract_math_expressions(query):
        return "agent"
    return "rag"


class ConversationalOrchestrator:
    """Unified Streaming LangChain RAG + ReAct Agent Orchestrator for Task 4."""

    def __init__(self, rag_engine: StreamingDocumentRAG) -> None:
        self.rag_engine = rag_engine

    def _build_tools(self) -> dict[str, Any]:
        rag_ref = self.rag_engine

        @tool("rag_knowledge_search")
        def rag_knowledge_search_tool(query: str) -> str:
            """Search the indexed FAISS customer/knowledge documents for grounded citations."""
            passages = rag_ref.retrieve(query, top_k=4)
            if not passages:
                return json.dumps({"results": [], "message": "No indexed documents matched."})
            return json.dumps(
                [
                    {"source": p.source, "page": p.page, "score": p.score, "excerpt": p.excerpt}
                    for p in passages
                ],
                indent=2,
            )

        tools = [rag_knowledge_search_tool, python_calculator_tool, local_file_reader_tool, web_search_tool]
        return {t.name: t for t in tools}

    def run_and_stream(
        self,
        query: str,
        *,
        mode: str = "Hybrid Auto (RAG + Agent)",
        provider: str = "local",
        model: Optional[str] = None,
        chat_history: Optional[list[dict[str, Any]]] = None,
        top_k: int = 4,
        stream_delay: float = 0.015,
        status_callback: Optional[Callable[[str], None]] = None,
    ) -> tuple[Iterator[str], dict[str, Any]]:
        """Execute retrieval/reasoning, optionally updating status, and return token stream + metadata."""
        started = time.perf_counter()
        cleaned_q = query.strip()
        if not cleaned_q:
            raise ValueError("Please enter a prompt.")

        chosen_route = "rag"
        if "Agent" in mode and "Hybrid" not in mode:
            chosen_route = "agent"
        elif "Hybrid" in mode:
            chosen_route = classify_hybrid_intent(cleaned_q)

        # Route 1: Document RAG (FAISS + LCEL)
        if chosen_route == "rag":
            if status_callback:
                status_callback("Searching FAISS vector store with LangChain Retriever...")
            citations, token_iter, meta = self.rag_engine.prepare_stream(
                cleaned_q,
                chat_history=chat_history,
                provider=provider,
                model=model,
                top_k=top_k,
                stream_delay=stream_delay,
            )
            elapsed_ms = int((time.perf_counter() - started) * 1000)
            return token_iter, {
                "route": "Document RAG (FAISS)",
                "provider": meta["provider"],
                "model": meta["model"],
                "citations": citations,
                "agent_steps": [],
                "tools_used": ["faiss_retriever"],
                "elapsed_ms": elapsed_ms,
            }

        # Route 2: ReAct Multi-Tool Agent
        tools_map = self._build_tools()
        tools_used: list[str] = []
        steps: list[AgentStep] = []
        resolved_model = (model or "").strip() or (
            "autonomous-react-stream-v1" if provider == "local" else RAG_DEFAULT_MODELS.get(provider, "gemini-2.5-flash")
        )

        if provider == "local":
            final_text, steps, tools_used = self._run_offline_react(
                cleaned_q, tools_map, chat_history=chat_history, status_callback=status_callback
            )
            token_iter = stream_text_tokens(final_text, delay_seconds=stream_delay)
        else:
            final_text, steps, tools_used, prompt_for_final = self._run_llm_react(
                cleaned_q, tools_map, provider=provider, model=resolved_model, chat_history=chat_history, status_callback=status_callback
            )
            if prompt_for_final:
                token_iter = (
                    _stream_gemini_prompt(prompt_for_final, resolved_model, None)
                    if provider == "gemini"
                    else _stream_openai_prompt(prompt_for_final, resolved_model, None)
                )
            else:
                token_iter = stream_text_tokens(final_text, delay_seconds=stream_delay)

        elapsed_ms = int((time.perf_counter() - started) * 1000)
        return token_iter, {
            "route": "ReAct Multi-Tool Agent",
            "provider": provider,
            "model": resolved_model,
            "citations": [],
            "agent_steps": steps,
            "tools_used": list(dict.fromkeys(tools_used)),
            "elapsed_ms": elapsed_ms,
        }

    def _run_llm_react(
        self,
        query: str,
        tools_map: dict[str, Any],
        *,
        provider: str,
        model: str,
        chat_history: Optional[list[dict[str, Any]]],
        status_callback: Optional[Callable[[str], None]],
        max_steps: int = 5,
    ) -> tuple[str, list[AgentStep], list[str], Optional[str]]:
        tool_desc = "\n".join(f"- {name}: {t.description}" for name, t in tools_map.items())
        tool_names = ", ".join(tools_map.keys())
        history_str = format_history_window(chat_history)
        scratchpad = ""
        steps: list[AgentStep] = []
        tools_used: list[str] = []

        for step_num in range(1, max_steps + 1):
            if status_callback:
                status_callback(f"Reasoning Step {step_num}...")
            prompt = REACT_SYSTEM_PROMPT.format(
                tool_descriptions=tool_desc,
                tool_names=tool_names,
                history=history_str,
                query=query,
                scratchpad=scratchpad,
            )
            if provider == "gemini":
                key = resolve_api_key("gemini")
                import google.generativeai as genai

                genai.configure(api_key=key)
                gm = genai.GenerativeModel(
                    model_name=model,
                    generation_config=genai.GenerationConfig(temperature=0.1, stop_sequences=["Observation:"]),
                )
                raw = gm.generate_content(prompt).text or ""
            else:
                key = resolve_api_key("openai")
                headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
                with httpx.Client(timeout=60.0) as client:
                    resp = client.post(
                        "https://api.openai.com/v1/chat/completions",
                        headers=headers,
                        json={"model": model, "temperature": 0.1, "stop": ["Observation:"], "messages": [{"role": "user", "content": prompt}]},
                    )
                    if resp.status_code >= 400:
                        raise RuntimeError(f"OpenAI error ({resp.status_code}): {resp.text}")
                    raw = resp.json()["choices"][0]["message"]["content"]

            thought, action, action_input, maybe_final = _parse_react_output(raw)
            if maybe_final is not None:
                stream_prompt = (
                    f"Based strictly on these verified tool observations:\n{scratchpad}\n\n"
                    f"Write a concise, clear final response to: {query}"
                    if scratchpad
                    else None
                )
                return maybe_final, steps, tools_used, stream_prompt

            if not action or action not in tools_map:
                return raw.strip(), steps, tools_used, None

            if status_callback:
                status_callback(f"Invoking `{action}` ({action_input[:45]})...")
            obs = str(tools_map[action].invoke(action_input or ""))
            tools_used.append(action)
            steps.append(AgentStep(step_num, thought, action, action_input or "", obs))
            scratchpad += f"\nThought: {thought}\nAction: {action}\nAction Input: {action_input or ''}\nObservation: {obs}\n"

        fallback_final = steps[-1].observation if steps else "No tool observations recorded."
        return fallback_final, steps, tools_used, None

    def _run_offline_react(
        self,
        query: str,
        tools_map: dict[str, Any],
        *,
        chat_history: Optional[list[dict[str, Any]]],
        status_callback: Optional[Callable[[str], None]],
    ) -> tuple[str, list[AgentStep], list[str]]:
        steps: list[AgentStep] = []
        tools_used: list[str] = []
        step_num = 0
        q_lower = query.lower()

        available = [f["name"] for f in list_workspace_files()]
        target_files = _detect_mentioned_files(query, available)
        file_contents: dict[str, str] = {}

        for fname in target_files:
            step_num += 1
            if status_callback:
                status_callback(f"Step {step_num}: Reading workspace file `{fname}`...")
            obs = str(tools_map["local_file_reader"].invoke(fname))
            tools_used.append("local_file_reader")
            steps.append(AgentStep(step_num, f"Read '{fname}' from Task 4/workspace_files.", "local_file_reader", fname, obs))
            try:
                parsed = json.loads(obs)
                if "content" in parsed:
                    file_contents[fname] = parsed["content"]
            except Exception:
                pass

        math_exprs = _extract_math_expressions(query)
        calc_results: list[dict[str, Any]] = []

        # Derived file calculations
        if "project_budget.json" in file_contents:
            try:
                b = json.loads(file_contents["project_budget.json"])
                if "approved_budget_usd" in b and "spent_to_date_usd" in b:
                    expr = f"{b['approved_budget_usd']} - {b['spent_to_date_usd']}"
                    math_exprs.append(expr)
            except Exception:
                pass
        if "q4_sales_report.csv" in file_contents:
            try:
                rows = list(csv.DictReader(io.StringIO(file_contents["q4_sales_report.csv"])))
                terms = [f"({r['units_sold']} * {r['unit_price_usd']} * (1 - {r['discount_pct']}/100))" for r in rows]
                if terms:
                    math_exprs.append(" + ".join(terms))
            except Exception:
                pass
        if "vendor_pricing_notes.txt" in file_contents:
            txt = file_contents["vendor_pricing_notes.txt"]
            m_price = re.search(r"\$([0-9]+(?:\.[0-9]+)?)\s+per seat per month", txt, re.I)
            m_seats = re.search(r"headcount[^0-9]*([0-9]+)", txt, re.I)
            m_disc = re.search(r"([0-9]+)%\s*off", txt, re.I)
            if m_price and m_seats:
                disc = float(m_disc.group(1)) if m_disc else 0.0
                math_exprs.append(f"round({m_seats.group(1)} * {m_price.group(1)} * 12 * (1 - {disc}/100), 2)")

        for expr in list(dict.fromkeys(math_exprs)):
            step_num += 1
            if status_callback:
                status_callback(f"Step {step_num}: Computing `{expr}`...")
            obs = str(tools_map["python_calculator"].invoke(expr))
            tools_used.append("python_calculator")
            steps.append(AgentStep(step_num, f"Compute expression '{expr}'.", "python_calculator", expr, obs))
            try:
                calc_results.append(json.loads(obs))
            except Exception:
                pass

        web_results: Optional[dict[str, Any]] = None
        if any(w in q_lower for w in ("search", "web", "news", "latest", "online", "duckduckgo", "price", "release")) or (
            not target_files and not math_exprs
        ):
            # Check if RAG has matches first if not explicitly asking web search
            rag_matches: list[Any] = []
            if not any(w in q_lower for w in ("search", "web", "news", "latest", "online", "duckduckgo")):
                step_num += 1
                if status_callback:
                    status_callback(f"Step {step_num}: Checking RAG Knowledge Store...")
                rag_obs = str(tools_map["rag_knowledge_search"].invoke(query))
                tools_used.append("rag_knowledge_search")
                steps.append(AgentStep(step_num, "Check indexed documents via rag_knowledge_search.", "rag_knowledge_search", query, rag_obs))
                try:
                    parsed_rag = json.loads(rag_obs)
                    if isinstance(parsed_rag, list) and parsed_rag:
                        rag_matches = parsed_rag
                except Exception:
                    pass

            if not rag_matches:
                step_num += 1
                if status_callback:
                    status_callback(f"Step {step_num}: Running live web search...")
                w_obs = str(tools_map["web_search"].invoke(query))
                tools_used.append("web_search")
                steps.append(AgentStep(step_num, f"Run live web search for '{query}'.", "web_search", query, w_obs))
                try:
                    web_results = json.loads(w_obs)
                except Exception:
                    pass

        parts: list[str] = []
        if file_contents:
            parts.append("**Files Inspected:** " + ", ".join(f"`{k}`" for k in file_contents.keys()))
        for cr in calc_results:
            if "formatted" in cr:
                parts.append(f"**Calculation Result:** `{cr['expression']}` = **{cr['formatted']}**")
        if web_results:
            items = web_results.get("results", [])
            if items:
                lines = [f"- **{it.get('title')}** ([link]({it.get('url')})): {it.get('snippet')}" for it in items[:3]]
                parts.append(f"**Live {web_results.get('engine', 'Web').title()} Search Results:**\n" + "\n".join(lines))
            else:
                parts.append("Live web search returned no matching results.")

        if not parts and steps:
            last_obs = steps[-1].observation
            try:
                rag_list = json.loads(last_obs)
                if isinstance(rag_list, list) and rag_list:
                    lines = [f"- {item['excerpt'][:220]}... `[Source: {item['source']}, Page {item['page']}]`" for item in rag_list[:3]]
                    parts.append("**Document Knowledge Base Matches:**\n" + "\n".join(lines))
            except Exception:
                parts.append(last_obs)

        final_answer = "\n\n".join(parts) if parts else "Completed agent reasoning steps."
        return final_answer, steps, tools_used

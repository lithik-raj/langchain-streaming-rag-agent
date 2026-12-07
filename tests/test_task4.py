"""Automated unit and Streamlit AppTest verification suite for Task 4."""

from __future__ import annotations

import shutil
import sys
import tempfile
import unittest
from pathlib import Path

TASK4_DIR = Path(__file__).resolve().parent.parent
if str(TASK4_DIR) not in sys.path:
    sys.path.insert(0, str(TASK4_DIR))

from agent_engine import ConversationalOrchestrator, classify_hybrid_intent, evaluate_math_expression
from rag_engine import StreamingDocumentRAG
from sample_builder import ensure_sample_pdf


class TestTask4Pipelines(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_dir = Path(tempfile.mkdtemp(prefix="task4_test_"))
        self.rag = StreamingDocumentRAG(storage_dir=self.tmp_dir / "vs")
        sample_pdf = ensure_sample_pdf(TASK4_DIR / "samples" / "customer_sla_handbook.pdf")
        sample_faq = TASK4_DIR / "samples" / "customer_billing_faq.txt"
        self.rag.ingest_paths([sample_pdf, sample_faq], chunk_size=500, chunk_overlap=100)
        self.orchestrator = ConversationalOrchestrator(self.rag)

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp_dir, ignore_errors=True)

    def test_rag_streaming_returns_citations_and_tokens(self) -> None:
        citations, token_iter, meta = self.rag.prepare_stream(
            "What is the monthly uptime SLA for Enterprise Tier?",
            provider="local",
            stream_delay=0.0,
        )
        tokens = list(token_iter)
        full_text = "".join(tokens)
        self.assertGreater(len(citations), 0)
        self.assertGreater(len(tokens), 3)
        self.assertIn("99.95%", full_text)
        self.assertIn("[Source:", full_text)
        self.assertEqual(meta["provider"], "local")

    def test_hybrid_router_routes_math_and_budget_to_agent(self) -> None:
        self.assertEqual(classify_hybrid_intent("Read project_budget.json and calculate remaining budget."), "agent")
        self.assertEqual(classify_hybrid_intent("What is the monthly uptime SLA?"), "rag")

        token_iter, meta = self.orchestrator.run_and_stream(
            "Read project_budget.json and calculate remaining budget.",
            mode="Hybrid Auto (RAG + Agent)",
            provider="local",
            stream_delay=0.0,
        )
        full_text = "".join(token_iter)
        self.assertEqual(meta["route"], "ReAct Multi-Tool Agent")
        self.assertIn("16750", full_text)
        self.assertIn("local_file_reader", meta["tools_used"])
        self.assertIn("python_calculator", meta["tools_used"])

    def test_calculator_evaluator(self) -> None:
        raw = evaluate_math_expression("round(12 * 49 * 12 * (1 - 15/100), 2)")
        self.assertIn("5997.6", raw)


class TestTask4StreamlitApp(unittest.TestCase):
    def test_streamlit_apptest_chat_and_clear_session(self) -> None:
        from streamlit.testing.v1 import AppTest

        at = AppTest.from_file(str(TASK4_DIR / "app.py"), default_timeout=20)
        at.run()
        self.assertFalse(at.exception, f"Initial render failed: {at.exception}")
        self.assertEqual(len(at.session_state["messages"]), 0)
        self.assertTrue(at.session_state["session_id"].startswith("sess-"))

        # Submit a RAG prompt via chat_input
        at.chat_input[0].set_value("What file formats are supported for customer uploads?").run()
        self.assertFalse(at.exception, f"Chat submission failed: {at.exception}")
        self.assertEqual(len(at.session_state["messages"]), 2)
        assistant_reply = at.session_state["messages"][1]["content"]
        self.assertIn("PDF", assistant_reply)

        # Click 'Clear Chat' button in sidebar
        clear_btns = [b for b in at.sidebar.button if b.label == "Clear Chat"]
        self.assertEqual(len(clear_btns), 1)
        clear_btns[0].click().run()
        self.assertFalse(at.exception)
        self.assertEqual(len(at.session_state["messages"]), 0)


if __name__ == "__main__":
    unittest.main()

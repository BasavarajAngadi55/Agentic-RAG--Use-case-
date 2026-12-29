"""Milestone 2 (Part 2C): Agentic RAG Pipeline (LoopAgent + Skills + SQL & Hybrid RAG)."""

from __future__ import annotations

import asyncio
import json
import os
import time
import warnings
from pathlib import Path
from typing import AsyncGenerator

from google.adk.agents import BaseAgent, LlmAgent, LoopAgent, SequentialAgent
from google.adk.agents.callback_context import CallbackContext
from google.adk.agents.invocation_context import InvocationContext
from google.adk.events import Event, EventActions
from google.adk.models.lite_llm import LiteLlm
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.adk.skills import load_skills_from_dir
from google.adk.tools.skill_toolset import SkillToolset
from google.genai import types
from google.adk.tools.preload_memory_tool import PreloadMemoryTool
from prod_rag_agent.memory_and_state import save_turn_to_long_term_memory
from prod_rag_agent.guardrails import (
    input_guardrail_callback,
    output_guardrail_callback,
    tool_guardrail_callback,
)
from prod_rag_agent.db import DB_PATH, init_sql_db
from prod_rag_agent.rag import index_policy_docs
from prod_rag_agent.tools import (
    create_escalation_ticket,
    get_customer_and_orders,
    issue_direct_refund,
    search_company_policies,
)

warnings.filterwarnings("ignore", category=DeprecationWarning)

PACKAGE_DIR = Path(__file__).resolve().parent
PROMPTS_DIR = PACKAGE_DIR / "prompts"
SKILLS_DIR = PACKAGE_DIR / "skills"

# Ensure SQL database + RAG policy chunks exist on startup
if not DB_PATH.exists():
    init_sql_db(reset=False)
index_policy_docs()


def resolve_model():
    """Loads local Ollama model via LiteLLM (or Gemini string if configured)."""
    model_name = os.getenv("MODEL_NAME", "ollama_chat/gemma4:e2b").strip()
    if "/" in model_name and not model_name.startswith("models/"):
        api_base = os.getenv("OLLAMA_API_BASE", "http://127.0.0.1:11434").strip()
        num_ctx = int(os.getenv("OLLAMA_NUM_CTX", "16384"))
        num_predict = int(os.getenv("OLLAMA_NUM_PREDICT", "2048"))
        return LiteLlm(
            model=model_name,
            api_base=api_base,
            num_ctx=num_ctx,
            num_predict=num_predict,
        )
    return model_name


def load_active_system_prompt() -> str:
    """Loads Hill-Climbed best prompt if available, otherwise baseline v0."""
    best_path = PROMPTS_DIR / "system_prompt_best.md"
    v0_path = PROMPTS_DIR / "system_prompt_v0.md"
    target = best_path if best_path.exists() else v0_path
    return target.read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# 1. Safe Session State Initialization (Runs at start of every user turn)
# ---------------------------------------------------------------------------
async def initialize_turn_state(callback_context: CallbackContext) -> None:
    """Keeps multi-turn customer memory intact while resetting per-turn loop scratchpad."""
    state = callback_context.state
    # Persistent across turns in this conversation:
    if "active_customer_id" not in state:
        state["active_customer_id"] = "unknown"
    if "active_order_id" not in state:
        state["active_order_id"] = "none"

    # Fresh per-turn tracking for RAG loop, guardrails, and Online Eval telemetry:
    state["retrieved_policy_ids"] = []
    state["guardrail_events"] = []
    state["temp:turn_start_ts"] = time.perf_counter()
    state["rag_evidence"] = "(none gathered yet)"
    state["critic_feedback"] = (
        "First pass: fetch customer/order SQL facts and search all relevant company policies."
    )


async def _online_eval_after_turn(callback_context: CallbackContext) -> None:
    """Lazy wrapper so `python -m prod_rag_agent.evals.online_eval` runs without runpy warnings."""
    from prod_rag_agent.evals.online_eval import record_online_eval_callback

    await record_online_eval_callback(callback_context)


# ---------------------------------------------------------------------------
# 2. Custom Loop Stopper (Exits LoopAgent early as soon as Critic says PASS!)
# ---------------------------------------------------------------------------
class LoopStopper(BaseAgent):
    """Checks grounding_critic verdict and stops the RAG loop when evidence is complete."""

    async def _run_async_impl(
        self, ctx: InvocationContext
    ) -> AsyncGenerator[Event, None]:
        raw = ctx.session.state.get("critic_feedback", "")
        passed = False

        if isinstance(raw, dict):
            passed = str(raw.get("status", "")).upper() == "PASS"
        elif isinstance(raw, str):
            text_upper = raw.upper()
            if "STATUS: PASS" in text_upper or '"STATUS": "PASS"' in text_upper:
                passed = True
            else:
                try:
                    parsed = json.loads(raw.strip("` \n").removeprefix("json").strip())
                    passed = str(parsed.get("status", "")).upper() == "PASS"
                except Exception:
                    passed = False

        if passed:
            yield Event(author=self.name, actions=EventActions(escalate=True))
        else:
            yield Event(author=self.name)


# ---------------------------------------------------------------------------
# 3. Build the Agentic RAG Pipeline (LoopAgent -> Resolution Agent + Skills)
# ---------------------------------------------------------------------------
def build_prod_rag_pipeline(resolver_prompt: str | None = None) -> SequentialAgent:
    """Constructs the complete 2-stage Agentic RAG pipeline."""
    model = resolve_model()
    gen_cfg = types.GenerateContentConfig(temperature=0.0, max_output_tokens=2048)

    # Stage 1A: Detective — Queries SQL DB + Hybrid Policy RAG
    rag_researcher = LlmAgent(
        name="rag_researcher",
        model=model,
        generate_content_config=gen_cfg,
        description="Gathers SQL customer/order data and Hybrid RAG company policy sections.",
        instruction=(
            "You are the Agentic RAG Researcher. Do NOT write a final reply to the customer.\n"
            "Known active customer in session: {active_customer_id}\n"
            "Critic feedback / instructions for this pass: {critic_feedback}\n\n"
            "Steps:\n"
            "0. If the user's latest message is ONLY a greeting or small talk (e.g., 'hi', 'hello', 'hey', 'thanks') "
            "with no order, refund, warranty, or policy question: do NOT call any tools. Reply strictly with: GREETING_ONLY\n"
            "1. If a customer ID is mentioned (or already in active_customer_id != 'unknown'), "
            "call `get_customer_and_orders` to get exact loyalty_tier, category, total_amount, "
            "is_final_sale, and days_since_delivery.\n"
            "2. Call `search_company_policies` to retrieve official rules covering the customer's tier, "
            "product category/warranty, and refund dollar approval limits.\n"
            "3. Summarize ALL SQL facts and ALL retrieved Policy IDs (like REF-101, WAR-201, REF-103, VIP-301) "
            "clearly as bullet points."
        ),
        tools=[PreloadMemoryTool(), get_customer_and_orders, search_company_policies],
        before_model_callback=input_guardrail_callback,
        output_key="rag_evidence",
    )

    # Stage 1B: Strict Reviewer — Checks if any SQL or Policy evidence is missing
    grounding_critic = LlmAgent(
        name="grounding_critic",
        model=model,
        generate_content_config=gen_cfg,
        description="Verifies whether gathered SQL + Policy RAG evidence is complete.",
        disallow_transfer_to_parent=True,
        disallow_transfer_to_peers=True,
        instruction=(
            "You are the Grounding Critic reviewing this gathered evidence:\n"
            "{rag_evidence}\n\n"
            "Check:\n"
            "0. If the gathered evidence is `GREETING_ONLY`, reply strictly with:\n"
            "STATUS: PASS\n"
            "1. If the user asked about an order/customer, are the SQL order details present?\n"
            "2. Are the matching Policy Section IDs (e.g., return window REF-101/REF-102, "
            "defect warranty WAR-201 if defective electronics, and approval limit REF-103 if refunding) present?\n\n"
            "If EVERYTHING needed to answer accurately is present, reply strictly with:\n"
            "STATUS: PASS\n"
            "Otherwise reply strictly with:\n"
            "STATUS: FAIL - Missing: <exact search keywords rag_researcher should query next>"
        ),
        before_model_callback=input_guardrail_callback,
        output_key="critic_feedback",
    )

    agentic_rag_loop = LoopAgent(
        name="agentic_rag_loop",
        sub_agents=[
            rag_researcher,
            grounding_critic,
            LoopStopper(name="loop_stopper"),
        ],
        max_iterations=2,
    )

    # Stage 2: Resolver — Loads ADK Skills on demand, runs Action Tools & answers user
    skill_toolset = SkillToolset(skills=load_skills_from_dir(SKILLS_DIR))
    active_prompt = resolver_prompt or load_active_system_prompt()

    support_resolver = LlmAgent(
        name="support_resolver",
        model=model,
        generate_content_config=gen_cfg,
        description="Applies ADK SOP Skills, executes eligible refund/escalation tools, and replies with citations.",
        instruction=active_prompt,
        tools=[
            PreloadMemoryTool(),
            skill_toolset,
            issue_direct_refund,
            create_escalation_ticket,
            get_customer_and_orders,
            search_company_policies,
        ],
        before_model_callback=input_guardrail_callback,
        before_tool_callback=tool_guardrail_callback,
        after_model_callback=output_guardrail_callback,
    )

    return SequentialAgent(
        name="novatech_support_pipeline",
        description="Production Agentic RAG Customer Support Pipeline.",
        before_agent_callback=initialize_turn_state,
        after_agent_callback=[save_turn_to_long_term_memory, _online_eval_after_turn],
        sub_agents=[agentic_rag_loop, support_resolver],
    )


# Exported `root_agent` for `uv run adk web` and `uv run adk eval`
root_agent = build_prod_rag_pipeline()


# ---------------------------------------------------------------------------
# Quick Terminal Smoke Test
# ---------------------------------------------------------------------------
async def _smoke_test() -> None:
    init_sql_db(reset=True)
    index_policy_docs()

    session_service = InMemorySessionService()
    runner = Runner(
        app_name="prod_rag_agent",
        agent=root_agent,
        session_service=session_service,
    )
    session = await session_service.create_session(
        app_name="prod_rag_agent", user_id="aarav"
    )

    question = (
        "Hi, I am customer CUST-101. My Wireless Pro Headphones from order ORD-9001 "
        "stopped charging 40 days after delivery. Can I get a refund?"
    )
    print(f"\n[Customer]: {question}\n" + "-" * 70)

    msg = types.Content(role="user", parts=[types.Part.from_text(text=question)])
    async for event in runner.run_async(
        user_id="aarav", session_id=session.id, new_message=msg
    ):
        if event.content and event.content.parts:
            text = "".join(
                p.text or ""
                for p in event.content.parts
                if not getattr(p, "thought", False)
            ).strip()
            if text:
                print(f"\n[{event.author}]:\n{text}")


if __name__ == "__main__":
    asyncio.run(_smoke_test())
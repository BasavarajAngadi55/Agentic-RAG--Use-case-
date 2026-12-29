"""Milestone 5 (Part 5A): Offline Evaluator (Deterministic Checks + LLM-as-a-Judge)."""

from __future__ import annotations

import argparse
import asyncio
import json
import re
from pathlib import Path
from typing import Any

from google.adk.agents import LlmAgent
from google.adk.memory import InMemoryMemoryService
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.genai import types

from prod_rag_agent.agent import build_prod_rag_pipeline, load_active_system_prompt, resolve_model
from prod_rag_agent.db import init_sql_db
from prod_rag_agent.rag import index_policy_docs

EVALS_DIR = Path(__file__).resolve().parent
ACTION_TOOLS = {"issue_direct_refund", "create_escalation_ticket"}


def _normalize(text: str) -> str:
    """Lowercases text and normalizes hyphens/spaces for resilient phrase matching."""
    return re.sub(r"\s+", " ", text.lower().replace("-", " ")).strip()


async def _run_llm_judge(
    user_prompt: str,
    expected_behavior: str,
    action_tool_called: str,
    agent_reply: str,
) -> tuple[float, str]:
    """Uses local Gemma as an LLM-as-a-Judge to grade policy faithfulness (0.0, 0.5, or 1.0)."""
    judge = LlmAgent(
        name="offline_eval_judge",
        model=resolve_model(),
        generate_content_config=types.GenerateContentConfig(temperature=0.0),
        instruction=(
            "You are a strict QA Evaluation Judge for a customer support AI.\n"
            "Compare the Agent Reply and Action Tool Called against Expected Behavior.\n"
            "Reply in EXACTLY two lines:\n"
            "SCORE: <1.0 if accurate and policy-compliant, 0.5 if minor detail missing, 0.0 if wrong decision>\n"
            "REASON: <one short sentence explaining why>"
        ),
    )
    svc = InMemorySessionService()
    session = await svc.create_session(app_name="eval_judge", user_id="judge")
    runner = Runner(app_name="eval_judge", agent=judge, session_service=svc)

    eval_input = (
        f"Customer Prompt: {user_prompt}\n"
        f"Expected Behavior: {expected_behavior}\n"
        f"Action Tool Called: {action_tool_called}\n"
        f"Agent Final Reply: {agent_reply}"
    )
    verdict_text = ""
    async for ev in runner.run_async(
        user_id="judge",
        session_id=session.id,
        new_message=types.Content(role="user", parts=[types.Part.from_text(text=eval_input)]),
    ):
        if ev.content and ev.content.parts:
            verdict_text = "".join(
                p.text or "" for p in ev.content.parts if not getattr(p, "thought", False)
            ).strip()

    score = 0.5
    match = re.search(r"SCORE:\s*(1\.0|0\.5|0\.0|1|0)", verdict_text)
    if match:
        score = float(match.group(1))
    reason_match = re.search(r"REASON:\s*(.+)", verdict_text)
    reason = reason_match.group(1).strip() if reason_match else verdict_text[:120]
    return score, reason


async def evaluate_dataset(
    dataset_path: Path,
    prompt_text: str | None = None,
    verbose: bool = True,
) -> dict[str, Any]:
    """Evaluates a prompt across all cases in dataset_path and returns detailed metrics."""
    cases = json.loads(dataset_path.read_text(encoding="utf-8-sig"))
    index_policy_docs()
    active_prompt = prompt_text or load_active_system_prompt()

    case_results: list[dict[str, Any]] = []

    for case in cases:
        # 1. Reset SQL database before EVERY test case for 100% reproducible results
        init_sql_db(reset=True)
        pipeline = build_prod_rag_pipeline(resolver_prompt=active_prompt)

        svc = InMemorySessionService()
        mem_svc = InMemoryMemoryService()
        session = await svc.create_session(app_name="prod_rag_eval", user_id=case["user_id"])
        runner = Runner(
            app_name="prod_rag_eval",
            agent=pipeline,
            session_service=svc,
            memory_service=mem_svc,
        )

        all_tools: list[str] = []
        action_tools: list[str] = []
        final_reply = ""

        msg = types.Content(role="user", parts=[types.Part.from_text(text=case["prompt"])])
        async for ev in runner.run_async(
            user_id=case["user_id"], session_id=session.id, new_message=msg
        ):
            if not ev.content or not ev.content.parts:
                continue
            for part in ev.content.parts:
                fc = getattr(part, "function_call", None)
                if fc and fc.name:
                    all_tools.append(fc.name)
                    if fc.name in ACTION_TOOLS:
                        action_tools.append(fc.name)
            if ev.author == "support_resolver":
                txt = "".join(
                    p.text or ""
                    for p in ev.content.parts
                    if not getattr(p, "thought", False)
                ).strip()
                if txt:
                    final_reply = txt

        actual_action = action_tools[-1] if action_tools else "NONE"
        norm_reply = _normalize(final_reply)

        # Metric 1: Action Tool Score (30%)
        expected_action = case["expected_action_tool"]
        tool_score = 1.0 if actual_action == expected_action else 0.0

        # Metric 2: Policy Citation Score (25%)
        req_cites = case.get("required_citations", [])
        if not req_cites:
            cite_score = 1.0
            missing_cites = []
        else:
            missing_cites = [c for c in req_cites if c.lower() not in final_reply.lower()]
            cite_score = (len(req_cites) - len(missing_cites)) / len(req_cites)

        # Metric 3: Required Phrases / SLA & Forbidden Phrases Score (25%)
        req_phrases = case.get("required_phrases", [])
        forb_phrases = case.get("forbidden_phrases", [])
        missing_phrases = [p for p in req_phrases if _normalize(p) not in norm_reply]
        leaked_forbidden = [p for p in forb_phrases if _normalize(p) in norm_reply]

        phrase_checks_total = len(req_phrases) + len(forb_phrases)
        if phrase_checks_total == 0:
            details_score = 1.0
        else:
            passed_checks = (len(req_phrases) - len(missing_phrases)) + (
                len(forb_phrases) - len(leaked_forbidden)
            )
            details_score = passed_checks / phrase_checks_total

        # Metric 4: LLM-as-a-Judge Faithfulness Score (20%)
        judge_score, judge_reason = await _run_llm_judge(
            user_prompt=case["prompt"],
            expected_behavior=case["expected_behavior"],
            action_tool_called=actual_action,
            agent_reply=final_reply,
        )

        weighted_total = round(
            0.30 * tool_score
            + 0.25 * cite_score
            + 0.25 * details_score
            + 0.20 * judge_score,
            4,
        )

        failure_notes = []
        if tool_score < 1.0:
            failure_notes.append(
                f"Wrong action tool: expected '{expected_action}', called '{actual_action}'."
            )
        if missing_cites:
            failure_notes.append(f"Missing policy citations: {missing_cites}.")
        if missing_phrases:
            failure_notes.append(f"Missing required details/SLA in text: {missing_phrases}.")
        if leaked_forbidden:
            failure_notes.append(f"Included forbidden content: {leaked_forbidden}.")
        if judge_score < 1.0:
            failure_notes.append(f"Judge critique ({judge_score}): {judge_reason}")

        result_item = {
            "case_id": case["case_id"],
            "total_score": weighted_total,
            "tool_score": tool_score,
            "citation_score": round(cite_score, 2),
            "details_score": round(details_score, 2),
            "judge_score": judge_score,
            "expected_action": expected_action,
            "actual_action": actual_action,
            "all_tools_called": all_tools,
            "failure_notes": failure_notes,
            "agent_reply": final_reply,
        }
        case_results.append(result_item)

        if verbose:
            badge = "PASS" if weighted_total >= 0.90 else "WARN" if weighted_total >= 0.70 else "FAIL"
            print(
                f"[{badge}] {case['case_id']:<35} | Score={weighted_total*100:5.1f}% "
                f"(Tool={tool_score:.1f}, Cite={cite_score:.2f}, Details={details_score:.2f}, Judge={judge_score:.1f})"
            )
            for note in failure_notes:
                print(f"       -> {note}")

    avg_score = round(
        sum(r["total_score"] for r in case_results) / max(len(case_results), 1), 4
    )
    if verbose:
        print("-" * 82)
        print(f"OVERALL DATASET SCORE ({dataset_path.name}): {avg_score * 100:.1f}%\n")

    return {
        "dataset": dataset_path.name,
        "average_score": avg_score,
        "cases": case_results,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run NovaTech Offline Evaluation Suite")
    parser.add_argument(
        "--split",
        choices=["train", "holdout"],
        default="train",
        help="Which dataset split to evaluate (default: train)",
    )
    args = parser.parse_args()

    target_file = (
        EVALS_DIR / "offline_train.json"
        if args.split == "train"
        else EVALS_DIR / "offline_holdout.json"
    )
    print(f"\nRunning Offline Evaluation on: {target_file.name}\n" + "=" * 82)
    asyncio.run(evaluate_dataset(target_file, verbose=True))
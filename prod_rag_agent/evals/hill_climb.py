"""Milestone 5 (Part 5B): Automated Hill-Climbing Prompt Optimizer + Holdout Verification."""

from __future__ import annotations

import argparse
import asyncio
import json
import re
from pathlib import Path

from google.adk.agents import LlmAgent
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.genai import types

from prod_rag_agent.agent import PROMPTS_DIR, resolve_model
from prod_rag_agent.evals.offline_eval import EVALS_DIR, evaluate_dataset


def _clean_candidate_prompt(raw_text: str) -> str:
    """Strips markdown fences and guarantees required ADK state placeholders remain intact."""
    cleaned = raw_text.strip()
    # Remove outer ```markdown ... ``` fences if the local model added them
    fence_match = re.match(r"^```[a-zA-Z]*\s*\n(.*?)\n```$", cleaned, flags=re.DOTALL)
    if fence_match:
        cleaned = fence_match.group(1).strip()

    # Guarantee {active_customer_id} and {rag_evidence} placeholders are never lost
    if "{rag_evidence}" not in cleaned:
        cleaned = (
            "Active Customer in Session: {active_customer_id}\n"
            "Verified SQL & Policy Evidence gathered for this turn:\n"
            "{rag_evidence}\n\n" + cleaned
        )
    elif "{active_customer_id}" not in cleaned:
        cleaned = "Active Customer in Session: {active_customer_id}\n" + cleaned
    return cleaned


async def propose_candidate_prompt(current_prompt: str, failure_report: str) -> str:
    """Asks the Optimizer LLM to rewrite the system prompt to fix failed Train cases."""
    optimizer = LlmAgent(
        name="prompt_optimizer",
        model=resolve_model(),
        generate_content_config=types.GenerateContentConfig(temperature=0.3),
        instruction=(
            "You are a Senior AI Prompt Engineer optimizing a customer support agent's system prompt.\n"
            "Rules:\n"
            "1. Keep `{active_customer_id}` and `{rag_evidence}` placeholders exactly as written.\n"
            "2. NEVER hardcode specific customer IDs (like CUST-101) or order IDs (like ORD-9001).\n"
            "3. Write clear, general company policy rules that fix the reported failures without breaking passing rules:\n"
            "   - State exact manager review SLAs when escalating (4 hours for VIP [VIP-301], 24 hours for STANDARD).\n"
            "   - When denying ineligible claims (FINAL_SALE [REF-102], expired standard window [REF-101], or accidental water/drop damage [WAR-202]), call ZERO refund or ticket tools.\n"
            "   - Always cite all applicable bracketed Policy IDs ([REF-101], [REF-102], [REF-103], [WAR-201], [WAR-202], [VIP-301]).\n"
            "4. Output ONLY the complete new system prompt text—no explanations before or after."
        ),
    )

    svc = InMemorySessionService()
    session = await svc.create_session(
        app_name="hill_climb_opt",
        user_id="optimizer",
        state={
            "active_customer_id": "{active_customer_id}",
            "rag_evidence": "{rag_evidence}",
        },
    )
    runner = Runner(app_name="hill_climb_opt", agent=optimizer, session_service=svc)

    request_text = (
        f"CURRENT SYSTEM PROMPT:\n---\n{current_prompt}\n---\n\n"
        f"FAILURES OBSERVED ON TRAIN EVAL:\n{failure_report}\n\n"
        "Write the improved system prompt now:"
    )

    draft = ""
    async for ev in runner.run_async(
        user_id="optimizer",
        session_id=session.id,
        new_message=types.Content(role="user", parts=[types.Part.from_text(text=request_text)]),
    ):
        if ev.content and ev.content.parts:
            txt = "".join(
                p.text or "" for p in ev.content.parts if not getattr(p, "thought", False)
            ).strip()
            if txt:
                draft = txt

    return _clean_candidate_prompt(draft) if draft else current_prompt


def _build_failure_summary(eval_output: dict) -> str:
    """Extracts only failed cases (< 1.0) into a short bug report for the optimizer."""
    lines = []
    for c in eval_output["cases"]:
        if c["total_score"] < 1.0 and c["failure_notes"]:
            notes = "; ".join(c["failure_notes"])
            lines.append(f"- Case '{c['case_id']}' (score {c['total_score']*100:.1f}%): {notes}")
    return "\n".join(lines)


async def run_hill_climbing(iterations: int = 2) -> None:
    """Runs Baseline -> Hill-Climb Loop on Train -> Final Verification on Holdout."""
    v0_path = PROMPTS_DIR / "system_prompt_v0.md"
    best_path = PROMPTS_DIR / "system_prompt_best.md"
    train_file = EVALS_DIR / "offline_train.json"
    holdout_file = EVALS_DIR / "offline_holdout.json"

    v0_prompt = v0_path.read_text(encoding="utf-8-sig")

    print("\n" + "=" * 82)
    print("STEP 1: Scoring Baseline Prompt (v0) on TRAIN Dataset")
    print("=" * 82)
    baseline_train = await evaluate_dataset(train_file, prompt_text=v0_prompt, verbose=True)

    best_prompt = v0_prompt
    best_score = baseline_train["average_score"]
    current_eval = baseline_train

    history = [
        {
            "step": "v0_baseline",
            "train_score": best_score,
            "accepted": True,
        }
    ]

    # Step 2: Automated Hill-Climbing Loop
    for step_num in range(1, iterations + 1):
        if best_score >= 1.0:
            print("🎉 Reached 100.0% on Train Dataset — stopping climb early!\n")
            break

        failure_report = _build_failure_summary(current_eval)
        if not failure_report:
            print("🎉 Zero failure notes left on Train — stopping climb early!\n")
            break

        print("=" * 82)
        print(f"STEP 2.{step_num}: Hill-Climb Round {step_num}/{iterations} — Proposing Prompt Fix...")
        print("=" * 82)
        print(f"Targeting Failures:\n{failure_report}\n")

        candidate_prompt = await propose_candidate_prompt(best_prompt, failure_report)
        candidate_eval = await evaluate_dataset(
            train_file, prompt_text=candidate_prompt, verbose=True
        )
        cand_score = candidate_eval["average_score"]

        if cand_score > best_score:
            print(
                f"✅ CLIMB ACCEPTED! Train score improved: "
                f"{best_score*100:.1f}% --> {cand_score*100:.1f}%\n"
            )
            best_prompt = candidate_prompt
            best_score = cand_score
            current_eval = candidate_eval
            accepted = True
        else:
            print(
                f"↩️ ROLLED BACK! Candidate scored {cand_score*100:.1f}% "
                f"(did not beat current best {best_score*100:.1f}%).\n"
            )
            accepted = False

        history.append(
            {
                "step": f"round_{step_num}",
                "candidate_train_score": cand_score,
                "best_train_score_after": best_score,
                "accepted": accepted,
            }
        )

    # Step 3: Save Winning Prompt
    best_path.write_text(best_prompt, encoding="utf-8")
    print(f"🏆 Saved winning prompt to: {best_path}")

    # Step 4: Holdout Verification (Compare v0 vs Best on unseen questions if file exists!)
    print("\n" + "=" * 82)
    print("STEP 3: HOLDOUT CHECK (Unseen Final Exam: v0 vs Winning Best Prompt)")
    print("=" * 82)
    if holdout_file.exists():
        print("--- Holdout with Original v0 Prompt ---")
        holdout_v0 = await evaluate_dataset(holdout_file, prompt_text=v0_prompt, verbose=True)

        if best_prompt != v0_prompt:
            print("--- Holdout with Hill-Climbed BEST Prompt ---")
            holdout_best = await evaluate_dataset(holdout_file, prompt_text=best_prompt, verbose=True)
        else:
            holdout_best = holdout_v0

        holdout_v0_score = holdout_v0["average_score"]
        holdout_best_score = holdout_best["average_score"]
    else:
        print(f"⚠️ Skipping holdout check: '{holdout_file.name}' not found in {EVALS_DIR}.")
        holdout_v0_score = None
        holdout_best_score = None

    report = {
        "train_v0_score": baseline_train["average_score"],
        "train_best_score": best_score,
        "holdout_v0_score": holdout_v0_score,
        "holdout_best_score": holdout_best_score,
        "iterations": history,
    }
    report_path = EVALS_DIR / "hill_climb_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("=" * 82)
    print("📊 FINAL HILL-CLIMBING SCOREBOARD")
    print("=" * 82)
    print(
        f"  TRAIN   (Practice Cases)   : {report['train_v0_score']*100:5.1f}%  -->  {report['train_best_score']*100:5.1f}%"
    )
    if holdout_v0_score is not None and holdout_best_score is not None:
        print(
            f"  HOLDOUT (Unseen Cases)     : {holdout_v0_score*100:5.1f}%  -->  {holdout_best_score*100:5.1f}%"
        )
    else:
        print("  HOLDOUT (Unseen Cases)     : SKIPPED (offline_holdout.json not found)")
    print(f"  Saved Report               : {report_path}")
    print(f"  Active Prompt Updated      : {best_path}")
    print("=" * 82)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Automated Hill-Climbing Prompt Optimizer")
    parser.add_argument("--iterations", type=int, default=2, help="Max hill-climb rounds (default: 2)")
    args = parser.parse_args()

    asyncio.run(run_hill_climbing(iterations=args.iterations))
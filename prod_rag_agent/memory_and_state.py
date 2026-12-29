"""Milestone 3: Persistent SQLite Sessions (Sidebar Chats) + Cross-Session Long-Term Memory."""

from __future__ import annotations

import argparse
import asyncio
from pathlib import Path

from google.adk.agents.callback_context import CallbackContext
from google.adk.memory._sqlite_memory_service import SqliteMemoryService
from google.adk.runners import Runner
from google.adk.sessions.sqlite_session_service import SqliteSessionService
from google.genai import types

PACKAGE_DIR = Path(__file__).resolve().parent
SESSIONS_DB_PATH = PACKAGE_DIR / "sessions.db"
LONG_TERM_MEMORY_DB_PATH = PACKAGE_DIR / "long_term_memory.db"
APP_NAME = "prod_rag_agent"


def create_memory_services() -> tuple[SqliteSessionService, SqliteMemoryService]:
    """Creates disk-backed SQLite Session Service + SQLite Long-Term Memory Service."""
    session_service = SqliteSessionService(db_path=str(SESSIONS_DB_PATH))
    memory_service = SqliteMemoryService(db_path=LONG_TERM_MEMORY_DB_PATH)
    return session_service, memory_service


async def save_turn_to_long_term_memory(callback_context: CallbackContext) -> None:
    """ADK after_agent_callback: indexes the session into long_term_memory.db after each turn."""
    try:
        await callback_context.add_session_to_memory()
    except ValueError:
        # Gracefully skip if running inside an eval runner without a memory_service attached
        pass


async def get_or_create_session(
    session_service: SqliteSessionService,
    user_id: str,
    session_id: str,
):
    """Reopens an existing session from sessions.db (like clicking a past chat), or creates a new one."""
    existing = await session_service.get_session(
        app_name=APP_NAME, user_id=user_id, session_id=session_id
    )
    if existing is not None:
        return existing, False
    created = await session_service.create_session(
        app_name=APP_NAME, user_id=user_id, session_id=session_id
    )
    return created, True


async def send_chat_turn(
    user_id: str,
    session_id: str,
    message: str,
) -> str:
    """Runs 1 stateful turn using SQLite Sessions + SQLite Long-Term Memory."""
    from prod_rag_agent.agent import root_agent  # Lazy import avoids circular imports

    session_service, memory_service = create_memory_services()
    try:
        session, is_new = await get_or_create_session(session_service, user_id, session_id)
        status_label = "NEW CHAT CREATED" if is_new else "REOPENED SAVED CHAT"
        print(f"\n[{status_label}] user_id={user_id!r} | session_id={session_id!r}")
        print(f"[Saved State Before Turn]: {dict(session.state)}")

        runner = Runner(
            app_name=APP_NAME,
            agent=root_agent,
            session_service=session_service,
            memory_service=memory_service,
        )

        content = types.Content(role="user", parts=[types.Part.from_text(text=message)])
        final_reply = ""

        async for event in runner.run_async(
            user_id=user_id, session_id=session_id, new_message=content
        ):
            if event.author == "support_resolver" and event.content and event.content.parts:
                text = "".join(
                    p.text or ""
                    for p in event.content.parts
                    if not getattr(p, "thought", False)
                ).strip()
                if text:
                    final_reply = text

        # Also ensure the latest final reply event is flushed into long_term_memory.db
        updated_session = await session_service.get_session(
            app_name=APP_NAME, user_id=user_id, session_id=session_id
        )
        if updated_session is not None:
            await memory_service.add_session_to_memory(updated_session)

        return final_reply
    finally:
        await memory_service.close()
        await session_service.close()


async def run_three_act_demo() -> None:
    """Proves both Same-Session Persistence AND Cross-Session (+ New Chat) Memory!"""
    # Clean old demo DB files (including SQLite WAL/SHM sidecars) so you see a fresh test run
    for base in [SESSIONS_DB_PATH, LONG_TERM_MEMORY_DB_PATH]:
        for p in [base, base.with_name(base.name + "-wal"), base.with_name(base.name + "-shm")]:
            if p.exists():
                p.unlink()

    print("=" * 72)
    print("ACT 1: Monday Chat ('chat_monday') — Customer introduces ID + preference")
    print("=" * 72)
    q1 = (
        "Hi, I am customer CUST-101. Please remember my delivery note: whenever I have "
        "a hardware defect, I prefer a replacement shipped to my Bengaluru office. "
        "Can you check my headphones order ORD-9001 that stopped charging after 40 days?"
    )
    print(f"User: {q1}")
    r1 = await send_chat_turn(user_id="CUST-101", session_id="chat_monday", message=q1)
    print(f"\nAgent:\n{r1}")

    print("\n" + "=" * 72)
    print("ACT 2: Reopen SAME 'chat_monday' (Simulates reopening sidebar thread!)")
    print("=" * 72)
    q2 = "What about my cheaper cable order? Please refund that one directly."
    print(f"User: {q2}")
    r2 = await send_chat_turn(user_id="CUST-101", session_id="chat_monday", message=q2)
    print(f"\nAgent:\n{r2}")

    print("\n" + "=" * 72)
    print("ACT 3: Brand-New '+ New Chat' ('chat_friday_new') — Tests Long-Term Memory!")
    print("=" * 72)
    q3 = "Hi again! Do you remember which city office and resolution I prefer for defective items?"
    print(f"User: {q3}")
    r3 = await send_chat_turn(user_id="CUST-101", session_id="chat_friday_new", message=q3)
    print(f"\nAgent:\n{r3}")


async def interactive_cli(user_id: str, session_id: str) -> None:
    """Lets you chat interactively, quit anytime, and reopen any session_id later!"""
    print(f"Interactive Stateful Chat | user={user_id} | session={session_id}")
    print("Type 'exit' to close (your session & memories stay saved on disk!).\n")
    while True:
        msg = input("You> ").strip()
        if not msg or msg.lower() in {"exit", "quit"}:
            break
        reply = await send_chat_turn(user_id=user_id, session_id=session_id, message=msg)
        print(f"\nAgent>\n{reply}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Stateful Sessions + Long-Term Memory CLI")
    parser.add_argument("--demo", action="store_true", help="Run 3-Act persistence + memory demo")
    parser.add_argument("--chat", action="store_true", help="Start interactive stateful chat")
    parser.add_argument("--user", type=str, default="CUST-101", help="User ID (default: CUST-101)")
    parser.add_argument("--session", type=str, default="chat_day1", help="Session ID to open/resume")
    args = parser.parse_args()

    if args.chat:
        asyncio.run(interactive_cli(args.user, args.session))
    else:
        asyncio.run(run_three_act_demo())
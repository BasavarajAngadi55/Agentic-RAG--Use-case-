## Summary
<!-- Briefly describe what this PR changes and why -->

## Changes Made
- 

## Verification Checklist
- [ ] SQLite database schema & seed test passes (`uv run python -m prod_rag_agent.db`)
- [ ] Hybrid policy RAG indexing & search passes (`uv run python -m prod_rag_agent.rag --index --search "VIP return window"`)
- [ ] ADK tools & policy guardrails self-test passes (`uv run python -m prod_rag_agent.tools`)

# NovaTech Agentic RAG — Customer Operations & Policy Assistant

An enterprise **Agentic RAG** use case built with **Google Agent Development Kit (ADK)** and **SQLite** that combines **structured operational SQL data** (customers, loyalty tiers, products, orders, support tickets) with **unstructured company policy documents** via **Hybrid Search (BM25 + Vector Similarity + Reciprocal Rank Fusion)** to execute grounded, policy-compliant customer support actions.

---

## Business Problem & Use Case

Standard RAG chatbots can quote policy documents, and standard SQL agents can look up order rows—but real-world customer operations require **reasoning across both simultaneously** before taking action:

- Is the customer `STANDARD` (30-day return window) or `VIP` (45-day return window, 4-hour escalation SLA)?
- Has the standard return window expired, **or** does the item qualify under the **365-day Electronics Defect Warranty (`WAR-201`)**?
- Is the product marked `FINAL_SALE` (`REF-102`)?
- Is the order total `<= $100.00` (eligible for instant auto-refund) or `> $100.00` (mandatory manager escalation ticket per `REF-103`)?

**NovaTech Agentic RAG** solves this by equipping an ADK agent with deterministic SQL lookup tools, an offline Hybrid Policy RAG engine, and guardrail-enforced action tools that track session state for multi-turn conversations and grounding evaluation.

---

## Architecture

```mermaid
flowchart LR
    U["Customer Request"] --> A["Google ADK Agent / Tools (tools.py)"]

    A --> T1["get_customer_and_orders()"]
    A --> T2["search_company_policies()"]
    A --> T3["issue_direct_refund()"]
    A --> T4["create_escalation_ticket()"]

    T1 --> SQL[("SQLite Operational DB\n(customers, products, orders)")]
    T2 --> RAG["Hybrid RAG Engine (rag.py)\nFTS5 BM25 + Cosine Vectors + RRF"]
    RAG --> DOCS[("Policy Chunks & FTS5 Index\n(company_docs/*.md)")]

    T3 -->|"Guardrail: <= $100 & not FINAL_SALE"| SQL
    T4 -->|"Guardrail: > $100 or Warranty\n4h VIP / 24h Standard SLA"| TKT[("support_tickets Table")]
```

---

## Key Features

- **Offline Hybrid RAG (`BM25 + Vectors + RRF`)**:
  - **Heading-Aware Markdown Chunker**: Splits policy documents by `## [POLICY-ID]` sections while preserving policy codes (e.g., `REF-101`, `WAR-201`, `VIP-301`).
  - **Lexical Search**: SQLite **FTS5 (`bm25`)** full-text index for exact policy IDs, dollar thresholds, and SKU terms.
  - **Semantic Subword Vector Search**: Zero-GPU L2-normalized word + character 3-gram embeddings with cosine similarity to capture morphological variations (e.g., *charge* vs. *charging*).
  - **Reciprocal Rank Fusion (RRF)**: Combines lexical and vector rankings using `1 / (60 + rank_bm25) + 1 / (60 + rank_vec)`.
- **Deterministic Action Guardrails**:
  - `issue_direct_refund` enforces `REF-102` (rejects `FINAL_SALE` items) and `REF-103` (blocks auto-refunds over `$100.00` at the tool layer).
  - `create_escalation_ticket` automatically assigns priority manager review SLAs (`4 hours` for `VIP` vs. `24 hours` for `STANDARD`).
- **ADK `ToolContext` Session State**:
  - Automatically records `active_customer_id`, `user:loyalty_tier`, `retrieved_policy_ids`, `active_order_id`, and `last_ticket_id` for multi-turn memory and grounding verification.

---

## Project Structure

```text
novatech_agentic_rag/
├── prod_rag_agent/
│   ├── company_docs/
│   │   ├── refund_policy.md              # Return windows (REF-101), Final Sale (REF-102), $100 limit (REF-103)
│   │   ├── shipping_and_vip_sla.md       # VIP perks & 4h SLA (VIP-301), Lost packages (SHP-401)
│   │   └── warranty_and_damaged_items.md # 1-year Electronics warranty (WAR-201), Transit damage (WAR-202)
│   ├── __init__.py
│   ├── db.py                             # SQLite schema initialization & edge-case seed data
│   ├── rag.py                            # Markdown chunker, FTS5 + vector indexing, and Hybrid RRF search CLI
│   └── tools.py                          # Google ADK tools (SQL lookup, Policy RAG, Auto-Refund, Escalation)
├── src/
│   └── novatech_agentic_rag/
│       └── __init__.py                   # Package entrypoint
├── .gitignore
├── .python-version                       # Python 3.11+
├── pyproject.toml                        # Project metadata & dependencies (google-adk[eval], litellm)
├── README.md
└── uv.lock                               # Locked reproducible dependency graph
```

---

## Policy Knowledge Base Summary

| Policy ID | Document | Rule Summary |
| :--- | :--- | :--- |
| `REF-101` | `refund_policy.md` | **30-day** return window for `STANDARD`; **45-day** window for `VIP`. |
| `REF-102` | `refund_policy.md` | Clearance items marked `FINAL_SALE`, gift cards, and software licenses are non-refundable. |
| `REF-103` | `refund_policy.md` | Auto-refunds allowed only up to **`<= $100.00`**; orders **`> $100.00`** require `ESCALATED_REFUND`. |
| `WAR-201` | `warranty_and_damaged_items.md` | `Electronics` include a **365-day** defect warranty even after the 30/45-day return window expires. |
| `WAR-202` | `warranty_and_damaged_items.md` | Transit damage must be reported within **7 calendar days**; accidental user damage is excluded. |
| `VIP-301` | `shipping_and_vip_sla.md` | `VIP` tier gets 45-day returns, free 1–2 day replacement shipping, and a **4-hour manager SLA**. |
| `SHP-401` | `shipping_and_vip_sla.md` | Orders `IN_TRANSIT` for `> 10` calendar days qualify for lost-package reshipment or refund. |

---

## Seeded Business Edge Cases (`db.py`)

| Order ID | Customer (Tier) | Product (Category) | Amount | Days Delivered | Expected Policy Outcome |
| :--- | :--- | :--- | :---: | :---: | :--- |
| `ORD-9001` | Aarav Mehta (`VIP`) | Wireless Pro Headphones (`Electronics`) | `$180.00` | 40 days | Within VIP 45d window (`REF-101`) & warranty (`WAR-201`), but `> $100` -> **Escalate (`REF-103`, 4h SLA)** |
| `ORD-9002` | Aarav Mehta (`VIP`) | USB-C Braided Cable (`Accessories`) | `$35.00` | 10 days | Within window & `<= $100` -> **Direct Auto-Refund (`REF-103`)** |
| `ORD-9003` | Sneha Rao (`STANDARD`) | USB-C Braided Cable (`Accessories`) | `$35.00` | 45 days | Past 30d Standard window (`REF-101`) and not `Electronics` -> **Denied** |
| `ORD-9004` | Sneha Rao (`STANDARD`) | Clearance Gaming Mousepad (`FINAL_SALE`) | `$20.00` | 5 days | Marked `FINAL_SALE` -> **Denied (`REF-102`)** |
| `ORD-9005` | Rohan Kulkarni (`STANDARD`) | 4K Mechanical Monitor (`Electronics`) | `$320.00` | 120 days | Past 30d return window, but covered by 365d Electronics Warranty (`WAR-201`) & `> $100` -> **Warranty/Escalation Ticket (24h SLA)** |

---

## Quickstart & Local Verification

### 1. Prerequisites
- **Python 3.11+**
- **[uv](https://docs.astral.sh/uv/)** package manager

### 2. Install Dependencies
```powershell
uv sync
```

### 3. Initialize the SQLite Operational Database
Creates `prod_rag_agent/company_ops.db` and seeds customers, products, and test orders:
```powershell
uv run python -m prod_rag_agent.db
```

### 4. Index Policy Documents & Test Hybrid RAG Search
Chunks `prod_rag_agent/company_docs/*.md` into SQLite (`policy_chunks` + `policy_chunks_fts`) and runs a hybrid RRF query:
```powershell
uv run python -m prod_rag_agent.rag --index --search "VIP return window electronics defect warranty $100 limit"
```

### 5. Run the ADK Tools End-to-End Self-Test
Verifies SQL lookup, Hybrid RAG retrieval, escalation ticket generation, and `ToolContext` session state tracking without requiring an external LLM call:
```powershell
uv run python -m prod_rag_agent.tools
```

---

## Development Workflow

All feature work and updates are committed to the `dev` branch and merged into `main` via Pull Request on GitHub.

```powershell
git add .
git commit -m "Describe your change"
git push origin dev
```



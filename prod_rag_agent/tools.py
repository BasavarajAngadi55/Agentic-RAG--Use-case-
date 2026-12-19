"""Milestone 2 (Part 2A): ADK Tools connecting SQL Database + Hybrid Policy RAG."""

from __future__ import annotations

import uuid
from typing import Any

from google.adk.tools import ToolContext

from prod_rag_agent.db import get_connection, init_sql_db
from prod_rag_agent.rag import search_policy_hybrid


# ---------------------------------------------------------------------------
# Tool 1: SQL Lookup — Customer Profile & Their Orders
# ---------------------------------------------------------------------------
def get_customer_and_orders(customer_id: str, tool_context: ToolContext) -> dict[str, Any]:
    """Fetches a customer's profile (including STANDARD or VIP loyalty tier) and all their orders.

    Args:
        customer_id: The customer ID such as 'CUST-101' or 'CUST-102'.

    Returns:
        Dictionary with customer details and a list of their orders with product category and days since delivery.
    """
    cid = customer_id.strip().upper()
    conn = get_connection(readonly=True)
    try:
        cust = conn.execute(
            "SELECT customer_id, full_name, email, loyalty_tier FROM customers WHERE customer_id = ?",
            (cid,),
        ).fetchone()
        if not cust:
            return {"status": "not_found", "message": f"Customer '{cid}' was not found."}

        orders = conn.execute(
            """
            SELECT o.order_id, o.product_id, p.product_name, p.category,
                   p.is_final_sale, o.quantity, o.total_amount,
                   o.order_status, o.days_since_delivery
            FROM orders o
            JOIN products p ON o.product_id = p.product_id
            WHERE o.customer_id = ?
            ORDER BY o.order_id
            """,
            (cid,),
        ).fetchall()

        customer_dict = dict(cust)
        orders_list = [dict(r) for r in orders]

        # Save into ADK session state so multi-turn follow-ups remember this customer!
        tool_context.state["active_customer_id"] = cid
        tool_context.state["user:loyalty_tier"] = customer_dict["loyalty_tier"]

        return {
            "status": "success",
            "customer": customer_dict,
            "orders": orders_list,
        }
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# Tool 2: Hybrid RAG Lookup — Company Policy Documents
# ---------------------------------------------------------------------------
def search_company_policies(query: str, tool_context: ToolContext) -> dict[str, Any]:
    """Searches official NovaTech company policy documents (refunds, warranty, VIP perks, shipping).

    Args:
        query: Search keywords or question, e.g. 'VIP return window electronics defect warranty $100 limit'.

    Returns:
        Dictionary containing the top matching policy sections and their section IDs (like REF-101, WAR-201).
    """
    hits = search_policy_hybrid(query, top_k=3)

    # Track retrieved policy IDs in session state for grounding checks & online evals!
    seen_ids = list(tool_context.state.get("retrieved_policy_ids", []))
    for h in hits:
        if h["section_id"] not in seen_ids:
            seen_ids.append(h["section_id"])
    tool_context.state["retrieved_policy_ids"] = seen_ids

    return {
        "status": "success",
        "query": query,
        "matched_policies": hits,
    }


# ---------------------------------------------------------------------------
# Tool 3: Action Tool — Direct Auto-Refund (Only for eligible orders <= $100)
# ---------------------------------------------------------------------------
def issue_direct_refund(order_id: str, reason: str, tool_context: ToolContext) -> dict[str, Any]:
    """Issues an immediate refund for an eligible order with total_amount <= $100.00.

    Do NOT use this tool if total_amount > $100.00 or if is_final_sale == 1;
    use create_escalation_ticket for refunds over $100.00 per policy REF-103.

    Args:
        order_id: The order ID to refund, such as 'ORD-9002'.
        reason: Short explanation for the refund.

    Returns:
        Dictionary confirming the refund or explaining why direct refund was rejected.
    """
    oid = order_id.strip().upper()
    conn = get_connection()
    try:
        row = conn.execute(
            """
            SELECT o.order_id, o.customer_id, o.total_amount, o.order_status, p.is_final_sale
            FROM orders o
            JOIN products p ON o.product_id = p.product_id
            WHERE o.order_id = ?
            """,
            (oid,),
        ).fetchone()
        if not row:
            return {"status": "not_found", "message": f"Order '{oid}' not found."}
        if row["order_status"] == "REFUNDED":
            return {"status": "already_refunded", "order_id": oid}
        if row["is_final_sale"] == 1:
            return {
                "status": "denied_policy_REF_102",
                "message": f"Order '{oid}' is a FINAL_SALE item and cannot be refunded [REF-102].",
            }
        if float(row["total_amount"]) > 100.0:
            return {
                "status": "requires_escalation_REF_103",
                "message": (
                    f"Order '{oid}' totals ${row['total_amount']:.2f} (> $100.00 limit). "
                    "Call create_escalation_ticket instead [REF-103]."
                ),
            }

        conn.execute("UPDATE orders SET order_status = 'REFUNDED' WHERE order_id = ?", (oid,))
        conn.commit()
        tool_context.state["active_order_id"] = oid
        return {
            "status": "auto_refunded",
            "order_id": oid,
            "refunded_amount": float(row["total_amount"]),
            "policy_applied": "REF-103",
            "reason": reason,
        }
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# Tool 4: Action Tool — Manager Escalation / Warranty Ticket (> $100 or Swaps)
# ---------------------------------------------------------------------------
def create_escalation_ticket(
    order_id: str,
    ticket_type: str,
    notes: str,
    tool_context: ToolContext,
) -> dict[str, Any]:
    """Creates a support ticket for high-value refunds (> $100.00) or hardware warranty replacements.

    Args:
        order_id: The order ID, such as 'ORD-9001' or 'ORD-9005'.
        ticket_type: Either 'ESCALATED_REFUND' or 'WARRANTY_REPLACEMENT'.
        notes: Summary of customer issue and applicable policy IDs.

    Returns:
        Dictionary with the generated ticket_id and manager review SLA (4 hours for VIP, 24 hours for STANDARD).
    """
    oid = order_id.strip().upper()
    conn = get_connection()
    try:
        row = conn.execute(
            """
            SELECT o.order_id, o.customer_id, o.total_amount, c.loyalty_tier
            FROM orders o
            JOIN customers c ON o.customer_id = c.customer_id
            WHERE o.order_id = ?
            """,
            (oid,),
        ).fetchone()
        if not row:
            return {"status": "not_found", "message": f"Order '{oid}' not found."}

        ticket_id = f"TKT-{uuid.uuid4().hex[:6].upper()}"
        sla = "4 hours (VIP Priority [VIP-301])" if row["loyalty_tier"] == "VIP" else "24 hours (Standard)"

        conn.execute(
            """
            INSERT INTO support_tickets (ticket_id, customer_id, order_id, ticket_type, status, notes)
            VALUES (?, ?, ?, ?, 'OPEN_MANAGER_REVIEW', ?)
            """,
            (ticket_id, row["customer_id"], oid, ticket_type.strip().upper(), notes),
        )
        conn.commit()
        tool_context.state["active_order_id"] = oid
        tool_context.state["last_ticket_id"] = ticket_id

        return {
            "status": "ticket_created",
            "ticket_id": ticket_id,
            "order_id": oid,
            "customer_id": row["customer_id"],
            "loyalty_tier": row["loyalty_tier"],
            "ticket_type": ticket_type.strip().upper(),
            "manager_review_sla": sla,
        }
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# Quick Terminal Self-Test (Test all 4 tools without an LLM first!)
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    class _DummyContext:
        def __init__(self) -> None:
            self.state: dict[str, Any] = {}

    init_sql_db(reset=True)  # Ensure clean seed state
    ctx = _DummyContext()

    print("1) SQL Tool -> get_customer_and_orders('CUST-101'):")
    print(get_customer_and_orders("CUST-101", ctx))  # type: ignore[arg-type]

    print("\n2) RAG Tool -> search_company_policies('VIP return window defect warranty'):")
    rag_out = search_company_policies("VIP return window defect warranty", ctx)  # type: ignore[arg-type]
    print("Matched Section IDs:", [p["section_id"] for p in rag_out["matched_policies"]])

    print("\n3) Action Tool -> create_escalation_ticket('ORD-9001', ...):")
    print(create_escalation_ticket("ORD-9001", "ESCALATED_REFUND", "40d defect, VIP, $180", ctx))  # type: ignore[arg-type]

    print("\n4) Session State Recorded Automatically:")
    print(ctx.state)
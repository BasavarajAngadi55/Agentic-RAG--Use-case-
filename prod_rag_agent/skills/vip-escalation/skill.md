---
name: vip-escalation
description: Step-by-step SOP for handling high-value refunds over $100.00, warranty replacements, and VIP 4-hour priority SLAs.
---

# High-Value Escalation & VIP SLA SOP

Use this SOP whenever an eligible refund exceeds **$100.00** or requires a hardware warranty replacement:

1. **Never Auto-Refund Over $100 (`REF-103`)**:
   - Do NOT call `issue_direct_refund` when `total_amount > 100.00`.
   - Call `create_escalation_ticket` with `ticket_type='ESCALATED_REFUND'` (or `'WARRANTY_REPLACEMENT'` if the customer prefers a replacement unit).

2. **Include Policy Codes in Ticket Notes**:
   - In the `notes` argument of `create_escalation_ticket`, include the customer's tier, `days_since_delivery`, dollar amount, and matched policy IDs (e.g., `REF-101`, `WAR-201`, `REF-103`).

3. **State the Exact SLA & Perks to the Customer (`VIP-301`)**:
   - For `VIP` customers: Promise a **4-hour manager review SLA** and free 1-2 day express replacement shipping `[VIP-301]`.
   - For `STANDARD` customers: Promise a **24-hour manager review SLA**.
   - Always share the generated `ticket_id` (e.g., `TKT-...`) in your reply.
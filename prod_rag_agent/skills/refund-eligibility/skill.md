---
name: refund-eligibility
description: Step-by-step SOP checklist to decide whether an order qualifies for a return, refund, or 1-year hardware defect warranty.
---

# Refund & Warranty Eligibility SOP

Follow these 4 checks in exact order whenever a customer asks for a return, refund, or replacement:

1. **Check Final Sale First (`REF-102`)**:
   - Look at `is_final_sale` from `get_customer_and_orders`.
   - If `is_final_sale == 1`, DENY buyer's-remorse refunds and cite `[REF-102]`.

2. **Check Return Window by Loyalty Tier (`REF-101`)**:
   - If `loyalty_tier == 'STANDARD'`, standard return window is **<= 30 days** (`days_since_delivery <= 30`).
   - If `loyalty_tier == 'VIP'`, extended return window is **<= 45 days** (`days_since_delivery <= 45`).

3. **Check 1-Year Electronics Defect Warranty (`WAR-201`)**:
   - Even if the 30/45-day return window expired, check if `category == 'Electronics'` AND the customer reported a hardware defect (not charging, dead pixels, switch/power failure) within **<= 365 days**!
   - If yes, the order IS ELIGIBLE under `[WAR-201]` (unless customer caused accidental water/drop damage `[WAR-202]`).

4. **Check Dollar Amount Before Acting (`REF-103`)**:
   - If eligible AND `total_amount <= 100.00`: call `issue_direct_refund`.
   - If eligible AND `total_amount > 100.00`: NEVER call `issue_direct_refund` — load the `vip-escalation` skill or call `create_escalation_ticket`!
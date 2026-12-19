@'
# NovaTech Retail — Shipping SLAs & VIP Membership Perks

## [VIP-301] VIP Customer Benefits & Priority SLA
- `VIP` tier customers receive:
  1. Extended **45-day return window** (per `REF-101`).
  2. Free express replacement shipping (1-2 business days).
  3. **4-hour manager review SLA** on escalated tickets (`> $100` refunds), compared to 24 hours for `STANDARD` tier.

## [SHP-401] Delayed or Lost Package Policy
- Standard shipping takes 3-5 business days.
- If an order remains in `IN_TRANSIT` status for more than **10 calendar days** past the order date, the customer qualifies for a lost-package reshipment or refund.
'@ | Set-Content -Encoding UTF8 prod_rag_agent\company_docs\shipping_and_vip_sla.md
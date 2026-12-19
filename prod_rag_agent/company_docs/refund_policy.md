@'
# NovaTech Retail — Return & Refund Policy

## [REF-101] Return Window by Customer Tier
- **STANDARD Tier Customers**: Eligible for a full refund or exchange within **30 calendar days** of the delivery date.
- **VIP Tier Customers**: Eligible for an extended return and refund window of **45 calendar days** from the delivery date.
- Items returned after the applicable return window are denied for standard buyer's-remorse refunds (check Warranty Policy `WAR-201` if the item has a hardware defect).

## [REF-102] Non-Returnable & Final-Sale Items
- Digital gift cards, downloadable software licenses, and clearance items marked `FINAL_SALE` are strictly non-refundable.
- Opened personal-hygiene accessories (e.g., foam ear-tips sold separately) cannot be returned unless defective on arrival.

## [REF-103] Refund Approval Limits & Manager Escalation
- **Auto-Refund Limit (`<= $100.00`)**: Support agents may automatically process eligible refunds up to and including **$100.00**.
- **High-Value Refund Escalation (`> $100.00`)**: Any refund strictly exceeding **$100.00** MUST NOT be auto-refunded. The agent must create an `ESCALATED_REFUND` support ticket for manager sign-off and share the ticket ID with the customer.
'@ | Set-Content -Encoding UTF8 prod_rag_agent\company_docs\refund_policy.md
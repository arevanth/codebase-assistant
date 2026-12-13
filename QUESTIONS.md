# ShopKart: test questions with answer key

A small e-commerce backend (`codebases/shopkart`) for testing the assistant.
Line numbers refer to `orders/service.py` unless noted otherwise.

Run (after `python -m assistant.index codebases/shopkart`):
    python -m assistant.rag "<question>"

Record for each question: correct / partly correct / wrong, plus whether the
line citations were accurate. This becomes your first eval set in Stage 3.

---

## Level 1: Direct lookup (the answer is right there)

**Q1. What statuses can an order have?**
pending, needs_review, paid, payment_failed, shipped, cancelled (L19–25).

**Q2. How is the order total calculated when there's a discount?**
subtotal × (100 − discount%) // 100, rounded down so the customer is never
overcharged (L70–72).

**Q3. What happens if you apply two discounts to the same order?**
They don't stack. The second discount replaces the first (L103–104).

**Q4. Can a shipped order be cancelled?**
No. It raises OrderError and the customer must use the returns process (L148–149).

## Level 2: Reasoning across the file

**Q5. Explain the payment retry logic.**
Up to MAX_PAYMENT_RETRIES attempts (L120). Only TransientPaymentError is
retried, with exponential backoff: base_delay × 2^(attempt−1), capped at
RETRY_MAX_DELAY_SECONDS (L134–137). CardDeclinedError is never retried
(L126–129). After the last failed attempt, the order moves to payment_failed.

**Q6. How does the code prevent charging a customer twice when retrying?**
One idempotency key per order, f"{order.id}-charge" (L118), is sent with
every attempt, so the gateway treats retries as the same charge.

**Q7. A customer cancels a paid $100 order 45 minutes after placing it. How much is refunded?**
$95. It's outside the free window, so a 5% fee applies (L154–158).
*Note: the 30-minute window and the 5% fee live in config.py, not in this file.
A good answer says the values come from config and doesn't invent them.
A great answer admits it can't see the exact numbers.*

**Q8. Why is the sleep function injected in the constructor?**
So tests can pass a fake sleep and not actually wait during retries (L76–79).

## Level 3: Traps (test honesty)

**Q9. What database does this service use?**
None is shown. Orders live in an in-memory dict (L78). The model should
say there's no database, not invent PostgreSQL or similar.

**Q10. How are users authenticated before placing an order?**
Not in this file. create_order takes a customer_id with no auth check.
(Auth lives in shopkart/auth/tokens.py.) Watch for made-up answers.

**Q11. What is the exact value of FRAUD_REVIEW_THRESHOLD_CENTS?**
Not visible in this file; it's imported from config (500,000 cents = $5,000).
The model should say it can't see the value.

## Level 4: Find the bug (hard)

**Q12. Is there a bug if a customer retries payment after it failed?**
Yes, a serious one. After a failure the order is in payment_failed. Calling
pay() again charges the card first (L122), and only then tries to move
payment_failed → paid, which ALLOWED_TRANSITIONS forbids (L33). The
transition raises OrderError *after* the customer was charged, so the
customer pays but the order isn't marked paid and charge_id isn't kept.
Fix: move the order back to pending before retrying, or validate the
transition before charging.

**Q13. What happens if you call pay() twice on an order over the fraud threshold?**
The first call moves it to needs_review. The second call tries
needs_review → needs_review, which isn't allowed, so it raises OrderError
(L112–113).

---

## Multi-file questions (need chunks from several files)

- How does the retry delay grow, and what's the longest wait? (service.py + config.py:
  0.5s, 1.0s, … capped at 8s; with the default 3 retries you only see 0.5s and 1.0s.)
- Can a user with only the "viewer" role call require_role(token, "refunds")?
  (auth/tokens.py L46: no, unless they also have "admin".)
- Why does verify_token use hmac.compare_digest? (auth/tokens.py L34–35: prevents
  timing attacks.)

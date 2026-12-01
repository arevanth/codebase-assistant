"""Central configuration for ShopKart. Values can be overridden with env vars."""
import os

MAX_PAYMENT_RETRIES = int(os.getenv("SHOPKART_MAX_PAYMENT_RETRIES", "3"))
RETRY_BASE_DELAY_SECONDS = float(os.getenv("SHOPKART_RETRY_BASE_DELAY", "0.5"))
RETRY_MAX_DELAY_SECONDS = 8.0

# Orders above this total (in cents) need manual fraud review before payment.
FRAUD_REVIEW_THRESHOLD_CENTS = 500_000  # $5,000

# Customers can cancel without a fee within this window after placing an order.
FREE_CANCELLATION_WINDOW_MINUTES = 30
CANCELLATION_FEE_PERCENT = 5

MAX_DISCOUNT_PERCENT = 50

TOKEN_TTL_SECONDS = 15 * 60
TOKEN_SECRET = os.getenv("SHOPKART_TOKEN_SECRET", "dev-only-secret")

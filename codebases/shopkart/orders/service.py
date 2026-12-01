"""Order lifecycle: create, pay, cancel, refund."""
import logging
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from enum import Enum

from codebases.shopkart import config
from codebases.shopkart.payments.gateway import (
    CardDeclinedError,
    PaymentGateway,
    TransientPaymentError,
)

log = logging.getLogger(__name__)


class OrderStatus(str, Enum):
    PENDING = "pending"
    NEEDS_REVIEW = "needs_review"
    PAID = "paid"
    PAYMENT_FAILED = "payment_failed"
    SHIPPED = "shipped"
    CANCELLED = "cancelled"


# Which status changes are legal. Anything not listed here is rejected.
ALLOWED_TRANSITIONS = {
    OrderStatus.PENDING: {OrderStatus.PAID, OrderStatus.PAYMENT_FAILED,
                          OrderStatus.NEEDS_REVIEW, OrderStatus.CANCELLED},
    OrderStatus.NEEDS_REVIEW: {OrderStatus.PENDING, OrderStatus.CANCELLED},
    OrderStatus.PAYMENT_FAILED: {OrderStatus.PENDING, OrderStatus.CANCELLED},
    OrderStatus.PAID: {OrderStatus.SHIPPED, OrderStatus.CANCELLED},
    OrderStatus.SHIPPED: set(),
    OrderStatus.CANCELLED: set(),
}


class OrderError(Exception):
    pass


@dataclass
class LineItem:
    sku: str
    quantity: int
    unit_price_cents: int

    @property
    def total_cents(self) -> int:
        return self.quantity * self.unit_price_cents


@dataclass
class Order:
    customer_id: str
    items: list[LineItem]
    id: str = field(default_factory=lambda: f"ord_{uuid.uuid4().hex[:10]}")
    status: OrderStatus = OrderStatus.PENDING
    discount_percent: int = 0
    charge_id: str | None = None
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))

    @property
    def subtotal_cents(self) -> int:
        return sum(item.total_cents for item in self.items)

    @property
    def total_cents(self) -> int:
        # Discount is applied to the subtotal; we round down so we never overcharge.
        return self.subtotal_cents * (100 - self.discount_percent) // 100


class OrderService:
    def __init__(self, gateway: PaymentGateway, sleep=time.sleep):
        self.gateway = gateway
        self.orders: dict[str, Order] = {}
        self._sleep = sleep  # injectable so tests don't actually wait

    # ---------- creation ----------

    def create_order(self, customer_id: str, items: list[LineItem]) -> Order:
        if not items:
            raise OrderError("Order must contain at least one item")
        for item in items:
            if item.quantity <= 0:
                raise OrderError(f"Invalid quantity for {item.sku}")
            if item.unit_price_cents < 0:
                raise OrderError(f"Negative price for {item.sku}")

        order = Order(customer_id=customer_id, items=items)
        self.orders[order.id] = order
        log.info("Created order %s for %s", order.id, customer_id)
        return order

    def apply_discount(self, order_id: str, percent: int) -> Order:
        order = self._get(order_id)
        if order.status != OrderStatus.PENDING:
            raise OrderError("Discounts can only be applied to pending orders")
        if not 0 < percent <= config.MAX_DISCOUNT_PERCENT:
            raise OrderError(f"Discount must be between 1 and {config.MAX_DISCOUNT_PERCENT}%")
        # Discounts don't stack: a new discount replaces the old one.
        order.discount_percent = percent
        return order

    # ---------- payment ----------

    def pay(self, order_id: str, card_token: str) -> Order:
        order = self._get(order_id)

        if order.total_cents > config.FRAUD_REVIEW_THRESHOLD_CENTS:
            self._transition(order, OrderStatus.NEEDS_REVIEW)
            log.warning("Order %s held for fraud review", order.id)
            return order

        # One key per order, so every retry is the same logical charge.
        idempotency_key = f"{order.id}-charge"

        for attempt in range(1, config.MAX_PAYMENT_RETRIES + 1):
            try:
                result = self.gateway.charge(card_token, order.total_cents, idempotency_key)
                order.charge_id = result.charge_id
                self._transition(order, OrderStatus.PAID)
                return order
            except CardDeclinedError:
                # Declines are final: retrying won't help and may trigger fraud flags.
                self._transition(order, OrderStatus.PAYMENT_FAILED)
                raise
            except TransientPaymentError:
                if attempt == config.MAX_PAYMENT_RETRIES:
                    self._transition(order, OrderStatus.PAYMENT_FAILED)
                    raise
                delay = min(config.RETRY_BASE_DELAY_SECONDS * 2 ** (attempt - 1),
                            config.RETRY_MAX_DELAY_SECONDS)
                log.warning("Payment attempt %d failed, retrying in %.1fs", attempt, delay)
                self._sleep(delay)

        raise OrderError("unreachable")  # loop always returns or raises

    # ---------- cancellation ----------

    def cancel_order(self, order_id: str, now: datetime | None = None) -> int:
        """Cancel an order. Returns the refunded amount in cents."""
        now = now or datetime.now(timezone.utc)
        order = self._get(order_id)

        if order.status == OrderStatus.SHIPPED:
            raise OrderError("Shipped orders must go through the returns process")

        refund_cents = 0
        if order.status == OrderStatus.PAID:
            window = timedelta(minutes=config.FREE_CANCELLATION_WINDOW_MINUTES)
            if now - order.created_at <= window:
                refund_cents = order.total_cents
            else:
                fee = order.total_cents * config.CANCELLATION_FEE_PERCENT // 100
                refund_cents = order.total_cents - fee
            self.gateway.refund(order.charge_id, refund_cents)

        self._transition(order, OrderStatus.CANCELLED)
        return refund_cents

    # ---------- helpers ----------

    def _get(self, order_id: str) -> Order:
        try:
            return self.orders[order_id]
        except KeyError:
            raise OrderError(f"Order {order_id} not found")

    def _transition(self, order: Order, new_status: OrderStatus) -> None:
        if new_status not in ALLOWED_TRANSITIONS[order.status]:
            raise OrderError(f"Cannot move order from {order.status.value} to {new_status.value}")
        log.info("Order %s: %s -> %s", order.id, order.status.value, new_status.value)
        order.status = new_status

"""Thin wrapper around the external payment provider."""
import logging
import random
import uuid
from dataclasses import dataclass

log = logging.getLogger(__name__)


class PaymentError(Exception):
    """Base class for payment failures."""


class TransientPaymentError(PaymentError):
    """Temporary failure (timeout, 503). Safe to retry."""


class CardDeclinedError(PaymentError):
    """The card was declined. Never retry: it will not succeed and may flag fraud."""


@dataclass
class ChargeResult:
    charge_id: str
    amount_cents: int


class PaymentGateway:
    def __init__(self, failure_rate: float = 0.0, decline_cards: set[str] | None = None):
        # failure_rate and decline_cards exist only to simulate the provider in tests.
        self.failure_rate = failure_rate
        self.decline_cards = decline_cards or set()
        self._charges: dict[str, int] = {}

    def charge(self, card_token: str, amount_cents: int, idempotency_key: str) -> ChargeResult:
        # The idempotency key guarantees a retried request never charges twice.
        if idempotency_key in self._charges:
            log.info("Duplicate charge request %s, returning original", idempotency_key)
            return ChargeResult(charge_id=idempotency_key, amount_cents=self._charges[idempotency_key])

        if card_token in self.decline_cards:
            raise CardDeclinedError(f"Card {card_token[-4:]} declined")
        if random.random() < self.failure_rate:
            raise TransientPaymentError("Provider timeout")

        self._charges[idempotency_key] = amount_cents
        return ChargeResult(charge_id=idempotency_key, amount_cents=amount_cents)

    def refund(self, charge_id: str, amount_cents: int) -> str:
        if charge_id not in self._charges:
            raise PaymentError(f"Unknown charge {charge_id}")
        if amount_cents > self._charges[charge_id]:
            raise PaymentError("Refund exceeds original charge")
        return f"rf_{uuid.uuid4().hex[:12]}"

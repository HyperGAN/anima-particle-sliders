"""Budget and deduplication checks for the bounded A1 Jev follow-up."""

from decimal import Decimal
from pathlib import Path
import sys
from unittest.mock import Mock

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import jev_tranche as tranche


class DummyImage:
    def identity(self):
        return {"sha256": "0" * 64}


def test_request_reservation_survives_ambiguous_call(tmp_path, monkeypatch):
    monkeypatch.setenv("NANOGPT_API_KEY", "offline-test")
    monkeypatch.setattr(tranche, "read_tariff", lambda _: (Decimal(".042"), 262144))
    transport = Mock(return_value=None)
    monkeypatch.setattr(tranche, "STOCK_DECIDE", transport)
    account = tranche.JevTranche(tmp_path, "offline-test")
    images = (DummyImage(),)
    questions = {"value": {"type": "noul", "instructions": "Example?"}}

    assert account.decide(images, "same image", questions) is None
    assert account.decide(images, "same image", questions) is None
    assert transport.call_count == 1
    totals = tranche.report(tmp_path)
    assert totals["total_attempts"] == 1
    assert totals["upper_usd"] == Decimal("0.011010048")
    with monkeypatch.context() as scoped:
        scoped.setattr(tranche, "MAX_ATTEMPTS", 1)
        with pytest.raises(RuntimeError, match="allocation exhausted"):
            account.decide(images, "another state", questions)
    with monkeypatch.context() as scoped:
        scoped.setattr(tranche, "MAX_NANODOLLARS", account.reservation * 2 - 1)
        with pytest.raises(RuntimeError, match="allocation exhausted"):
            account.decide(images, "another state", questions)
    assert transport.call_count == 1

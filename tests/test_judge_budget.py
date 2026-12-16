"""Cost cap of the LLM judge (task 12): no network, only the ledger arithmetic and persistence."""

import pytest

from finsight.judge import PRICES, BudgetExceeded, CostLedger


def test_ledger_prices_tokens_and_persists(tmp_path):
    path = tmp_path / "judge_cost.json"
    led = CostLedger(path, cap_usd=15, price_in=0.75, price_out=3.75)
    led.add(1_000_000, 0)
    led.add(0, 1_000_000)
    assert led.data["usd"] == pytest.approx(4.50)
    assert led.data["calls"] == 2
    again = CostLedger(path, cap_usd=15, price_in=0.75, price_out=3.75)  # a resumed run keeps the spend
    assert again.data["usd"] == pytest.approx(4.50)


def test_ledger_stops_before_cap(tmp_path):
    led = CostLedger(tmp_path / "c.json", cap_usd=1.0, price_in=1.0, price_out=1.0, margin_usd=0.10)
    led.add(800_000, 0)
    led.check()  # 0.80 + 0.10 < 1.00
    led.add(100_000, 0)
    with pytest.raises(BudgetExceeded):
        led.check()  # 0.90 + 0.10 >= 1.00


def test_flash_price_known():
    assert PRICES["gemini-3.8-flash"] == (0.75, 3.75)


def test_ledger_counts_several_models_against_one_cap(tmp_path):
    path = tmp_path / "task_cost.json"
    led = CostLedger(path, cap_usd=1.0, price_in=0.75, price_out=3.75, margin_usd=0.0)
    led.add(100_000, 10_000, model="claude-sonnet-5-5", price=(2.0, 10.0))  # 0.20 + 0.10
    led.add(400_000, 100_000, model="gemini-3.8-flash")  # 0.30 + 0.375, ledger's own prices
    assert led.data["usd"] == pytest.approx(0.975)
    assert led.data["models"]["claude-sonnet-5-5"]["usd"] == pytest.approx(0.30)
    assert led.data["models"]["gemini-3.8-flash"]["usd"] == pytest.approx(0.675)
    led.check()
    led.add(20_000, 0, model="claude-sonnet-5-5", price=(2.0, 10.0))  # 0.975 + 0.04 > 1.00
    with pytest.raises(BudgetExceeded):
        led.check()

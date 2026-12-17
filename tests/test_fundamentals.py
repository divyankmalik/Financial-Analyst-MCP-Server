"""Offline tests for company_fundamentals. Yahoo is replaced with fake .info dicts."""

import json

import pytest

from financial_analyst import fundamentals
from financial_analyst.data import MarketDataError
from financial_analyst.fundamentals import get_fundamentals

# Shaped like real yfinance 1.7.0 output for AAPL (values rounded).
AAPL_INFO = {
    "longName": "Apple Inc.",
    "shortName": "Apple",
    "sector": "Technology",
    "industry": "Consumer Electronics",
    "country": "United States",
    "marketCap": 4745774759936,
    "currentPrice": 326.57,
    "fiftyTwoWeekHigh": 360.83,
    "fiftyTwoWeekLow": 243.42,
    "trailingPE": 36.900566,
    "forwardPE": 30.887342,
    "priceToBook": 42.340206,
    "revenueGrowth": 0.117,       # fraction
    "profitMargins": 0.27604,     # fraction
    "debtToEquity": 84.286,       # ratio x 100
    "dividendYield": 0.32,        # already a percent
}


@pytest.fixture
def fake_yahoo(monkeypatch):
    """Replace fetch_info; tests set `fake_yahoo.info` and read `fake_yahoo.calls`."""
    class Fake:
        info: dict = {}
        calls: list = []

        def __call__(self, symbol):
            self.calls.append(symbol)
            return dict(self.info)

    fake = Fake()
    fake.calls = []
    monkeypatch.setattr(fundamentals, "fetch_info", fake)
    return fake


def test_maps_fields_and_converts_units(fake_yahoo):
    fake_yahoo.info = AAPL_INFO
    out = get_fundamentals(" aapl ")
    assert fake_yahoo.calls == ["AAPL"]                 # ticker cleaned first
    assert out["ticker"] == "AAPL"
    assert out["name"] == "Apple Inc."
    assert out["market_cap"] == 4745774759936
    assert isinstance(out["market_cap"], int)
    assert out["pe_trailing"] == 36.9
    assert out["pe_forward"] == 30.89
    assert out["revenue_growth_pct"] == 11.7            # 0.117 * 100
    assert out["profit_margin_pct"] == 27.6             # 0.27604 * 100
    assert out["debt_to_equity"] == 0.84                # 84.286 / 100
    assert out["dividend_yield_pct"] == 0.32            # NOT multiplied
    assert out["missing_fields"] == []
    assert "grow" in out["valuation_note"]
    json.dumps(out)


def test_missing_field_is_none_and_listed(fake_yahoo):
    fake_yahoo.info = {k: v for k, v in AAPL_INFO.items() if k != "debtToEquity"}
    out = get_fundamentals("AAPL")
    assert out["debt_to_equity"] is None
    assert out["missing_fields"] == ["debt_to_equity"]


def test_unknown_ticker_raises(fake_yahoo):
    fake_yahoo.info = {"trailingPegRatio": None}          # what yfinance returns for a fake symbol
    with pytest.raises(MarketDataError, match="ZZZNOTREAL"):
        get_fundamentals("ZZZNOTREAL")


def test_empty_ticker_raises_before_fetching(fake_yahoo):
    with pytest.raises(MarketDataError):
        get_fundamentals("   ")
    assert fake_yahoo.calls == []


def test_fallback_keys(fake_yahoo):
    info = {k: v for k, v in AAPL_INFO.items() if k not in ("longName", "currentPrice")}
    info["regularMarketPrice"] = 325.0
    fake_yahoo.info = info
    out = get_fundamentals("AAPL")
    assert out["name"] == "Apple"                       # shortName
    assert out["current_price"] == 325.0                # regularMarketPrice


@pytest.mark.parametrize("bad", ["Infinity", "n/a", float("nan"), float("inf")])
def test_non_numeric_values_become_none(fake_yahoo, bad):
    fake_yahoo.info = {**AAPL_INFO, "priceToBook": bad}
    out = get_fundamentals("AAPL")
    assert out["price_to_book"] is None
    assert "price_to_book" in out["missing_fields"]
    json.dumps(out, allow_nan=False)                    # strict JSON: no NaN/Infinity


@pytest.mark.parametrize(
    "trailing, forward, expected",
    [
        (36.9, 30.9, "grow"),
        (20.0, 25.0, "shrink"),
        (20.0, 20.0, "flat"),
        (None, 25.0, "no profit"),
        (None, None, None),
    ],
)
def test_valuation_note(fake_yahoo, trailing, forward, expected):
    fake_yahoo.info = {**AAPL_INFO, "trailingPE": trailing, "forwardPE": forward}
    note = get_fundamentals("AAPL")["valuation_note"]
    if expected is None:
        assert note is None
    else:
        assert expected in note

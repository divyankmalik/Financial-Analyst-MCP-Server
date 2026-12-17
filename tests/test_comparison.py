"""Offline tests for the multi-ticker helpers, compare_stocks and benchmark_stock.

No network: fetching is replaced with fake price tables where needed.
"""

import math

import numpy as np
import pandas as pd
import pytest

from financial_analyst import comparison, data
from financial_analyst.analysis import risk_ratios
from financial_analyst.comparison import (
    benchmark_stats,
    benchmark_stock,
    build_comparison_chart,
    compare_stocks,
    normalize,
    summarize_comparison,
)
from financial_analyst.data import MarketDataError, align_closes, clean_ticker, fetch_many
from tests.test_analysis import make_prices

# Fixed market returns used to build benchmark price series.
MARKET_RETURNS = [0.01, -0.02, 0.015, 0.03, -0.01, 0.005, -0.025, 0.02, 0.004, -0.008]


def prices_from_returns(returns, start=100.0):
    """A price table whose Close moves by exactly `returns` each period."""
    closes = start * np.cumprod([1.0] + [1 + r for r in returns])
    return make_prices(list(closes))


def closes_pair(stock_returns, market_returns=MARKET_RETURNS):
    frames = {
        "STOCK": prices_from_returns(stock_returns),
        "MKT": prices_from_returns(market_returns),
    }
    return align_closes(frames)


# ---------- clean_ticker ----------

def test_clean_ticker_normalizes():
    assert clean_ticker(" aapl ") == "AAPL"


@pytest.mark.parametrize("bad", [None, "", "   "])
def test_clean_ticker_rejects_empty(bad):
    with pytest.raises(MarketDataError):
        clean_ticker(bad)


# ---------- fetch_many ----------

def fake_fetch(ticker, start_date, end_date, interval="daily"):
    if ticker == "BAD":
        raise MarketDataError(f"No price data returned for {ticker}")
    return make_prices([100, 102, 101, 104, 103, 106])


def test_fetch_many_skips_failures_and_duplicates(monkeypatch):
    monkeypatch.setattr(data, "fetch_price_history", fake_fetch)
    frames, errors = fetch_many(["aapl", "MSFT", "AAPL", "bad", ""], "2024-01-01", "2024-02-01")
    assert list(frames) == ["AAPL", "MSFT"]
    assert set(errors) == {"BAD", ""}
    assert "No price data" in errors["BAD"]


# ---------- align_closes ----------

def test_align_closes_keeps_only_common_dates():
    a = make_prices([1, 2, 3])                         # Jan 1, 2, 3
    b = make_prices([10, 20, 30])
    b.index = b.index + pd.offsets.BDay(1)             # Jan 2, 3, 4
    out = align_closes({"A": a, "B": b})
    assert list(out.columns) == ["A", "B"]
    assert [d.strftime("%Y-%m-%d") for d in out.index] == ["2024-01-02", "2024-01-03"]
    assert out.loc["2024-01-02"].tolist() == [2.0, 10.0]
    assert "B" not in a.columns                        # inputs untouched


# ---------- risk_ratios ----------

def test_risk_ratios_match_formula():
    r = pd.Series([0.01, -0.02, 0.03, -0.01, 0.02])
    out = risk_ratios(r, "daily")
    annual_return = r.mean() * 252
    expected_sharpe = annual_return / (r.std(ddof=1) * math.sqrt(252))
    downside = r[r < 0]
    expected_sortino = annual_return / (downside.std(ddof=1) * math.sqrt(252))
    assert out["sharpe_ratio"] == round(expected_sharpe, 2)
    assert out["sortino_ratio"] == round(expected_sortino, 2)
    assert type(out["sharpe_ratio"]) is float


@pytest.mark.parametrize(
    "returns",
    [[0.01], [0.01, 0.01, 0.01]],   # too few returns; no volatility at all
)
def test_risk_ratios_none_when_undefined(returns):
    assert risk_ratios(pd.Series(returns)) == {"sharpe_ratio": None, "sortino_ratio": None}


def test_risk_ratios_sortino_needs_two_losses():
    out = risk_ratios(pd.Series([0.01, 0.02, -0.01, 0.03]))
    assert out["sharpe_ratio"] is not None
    assert out["sortino_ratio"] is None


def test_risk_ratios_bad_interval():
    with pytest.raises(ValueError):
        risk_ratios(pd.Series([0.01, -0.01]), "hourly")


# ---------- normalize ----------

def test_normalize_starts_every_column_at_100():
    closes = pd.DataFrame({"A": [50.0, 55.0, 60.0], "B": [400.0, 380.0, 420.0]})
    out = normalize(closes)
    assert out.iloc[0].tolist() == [100.0, 100.0]
    assert out["A"].tolist() == pytest.approx([100, 110, 120])
    assert out["B"].tolist() == pytest.approx([100, 95, 105])


# ---------- summarize_comparison ----------

def test_summarize_comparison_rankings():
    frames = {
        "FLAT": make_prices([100.0] * 40),
        "DOWN": make_prices(list(range(140, 100, -1))),
        "UP": make_prices([100 + i + (i % 3) for i in range(40)]),
    }
    out = summarize_comparison(frames, "daily")
    assert list(out["results"]) == ["FLAT", "DOWN", "UP"]
    assert set(out["results"]["UP"]) == {
        "return_pct", "volatility_annualized_pct", "max_drawdown_pct",
        "trend_signal", "sharpe_ratio",
    }
    assert out["rankings"]["by_return"] == ["UP", "FLAT", "DOWN"]
    assert out["rankings"]["by_drawdown"][0] == "FLAT"     # never fell
    assert out["rankings"]["by_drawdown"][-1] == "DOWN"
    assert out["results"]["FLAT"]["sharpe_ratio"] is None
    assert out["rankings"]["by_sharpe"][-1] == "FLAT"     # None goes last


# ---------- build_comparison_chart ----------

def test_build_comparison_chart_writes_html(tmp_path):
    frames = {"AAA": make_prices(list(range(100, 140))), "BBB": make_prices(list(range(50, 90)))}
    path = build_comparison_chart(normalize(align_closes(frames)), "daily", tmp_path)
    assert path.exists()
    assert path.name == "compare_AAA-BBB_2024-01-01_2024-02-23_daily.html"


# ---------- compare_stocks (validation runs before any network call) ----------

@pytest.mark.parametrize(
    "tickers",
    [["AAPL"], ["aapl", "AAPL"], ["A", "B", "C", "D", "E", "F"], ["AAPL", "", "  "]],
)
def test_compare_stocks_rejects_bad_ticker_counts(tickers):
    with pytest.raises(ValueError):
        compare_stocks(tickers, "2024-01-01", "2024-06-30")


def test_compare_stocks_reports_bad_ticker(monkeypatch, tmp_path):
    monkeypatch.setattr(data, "fetch_price_history", fake_fetch)
    out = compare_stocks(["AAA", "BBB", "BAD"], "2024-01-01", "2024-02-01", out_dir=tmp_path)
    assert out["tickers"] == ["AAA", "BBB"]
    assert list(out["errors"]) == ["BAD"]
    assert out["common_first_date"] == "2024-01-01"
    assert isinstance(out["chart_path"], str)


def test_compare_stocks_needs_two_successes(monkeypatch, tmp_path):
    monkeypatch.setattr(data, "fetch_price_history", fake_fetch)
    with pytest.raises(ValueError, match="BAD"):
        compare_stocks(["AAA", "BAD"], "2024-01-01", "2024-02-01", out_dir=tmp_path)


# ---------- benchmark_stats ----------

def test_benchmark_identical_returns():
    out = benchmark_stats(closes_pair(MARKET_RETURNS), "STOCK", "MKT")
    assert out["beta"] == 1.0
    assert out["correlation"] == 1.0
    assert out["r_squared"] == 1.0
    assert out["alpha_annualized_pct"] == 0.0
    assert out["excess_return_pct"] == 0.0
    assert out["tracking_error_pct"] == 0.0
    assert out["beat_benchmark"] is False
    assert out["beta_label"] == "moves roughly with the market"
    assert out["data_points"] == len(MARKET_RETURNS) + 1


def test_benchmark_double_returns():
    out = benchmark_stats(closes_pair([2 * r for r in MARKET_RETURNS]), "STOCK", "MKT")
    assert out["beta"] == 2.0
    assert out["correlation"] == 1.0
    assert out["alpha_annualized_pct"] == 0.0
    assert out["beta_label"] == "more volatile than the market"


def test_benchmark_opposite_returns():
    out = benchmark_stats(closes_pair([-r for r in MARKET_RETURNS]), "STOCK", "MKT")
    assert out["beta"] == -1.0
    assert out["correlation"] == -1.0
    assert out["beta_label"] == "less volatile than the market"


def test_benchmark_flat_market_has_no_beta():
    out = benchmark_stats(closes_pair(MARKET_RETURNS, [0.0] * len(MARKET_RETURNS)), "STOCK", "MKT")
    assert out["beta"] is None
    assert out["correlation"] is None
    assert out["beta_label"] is None


def test_benchmark_needs_three_returns():
    with pytest.raises(ValueError):
        benchmark_stats(closes_pair([0.01, 0.02], [0.01, -0.01]), "STOCK", "MKT")


def test_benchmark_stats_are_json_safe():
    import json
    out = benchmark_stats(closes_pair([2 * r for r in MARKET_RETURNS]), "STOCK", "MKT")
    json.dumps(out)


# ---------- benchmark_stock ----------

def test_benchmark_stock_rejects_same_symbol():
    with pytest.raises(ValueError):
        benchmark_stock("spy", "2024-01-01", "2024-06-30", benchmark=" SPY ")


def test_benchmark_stock_missing_side(monkeypatch):
    monkeypatch.setattr(data, "fetch_price_history", fake_fetch)
    with pytest.raises(MarketDataError):
        benchmark_stock("BAD", "2024-01-01", "2024-02-01")


def test_benchmark_stock_output(monkeypatch):
    monkeypatch.setattr(data, "fetch_price_history", fake_fetch)
    out = benchmark_stock("tsla", "2024-01-01", "2024-02-01")
    assert out["ticker"] == "TSLA"
    assert out["benchmark"] == comparison.DEFAULT_BENCHMARK
    assert "beta" in out

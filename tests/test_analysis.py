"""Offline tests: synthetic price data, no network calls."""

from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest

from financial_analyst.analysis import add_indicators, build_chart, compute_metrics
from financial_analyst.data import MarketDataError, to_records, validate_request


def make_prices(closes: list[float]) -> pd.DataFrame:
    idx = pd.date_range("2024-01-01", periods=len(closes), freq="B", name="Date")
    closes = np.asarray(closes, dtype=float)
    return pd.DataFrame(
        {
            "Open": closes,
            "High": closes * 1.01,
            "Low": closes * 0.99,
            "Close": closes,
            "Volume": np.full(len(closes), 1_000_000),
        },
        index=idx,
    )


# ---------- validate_request ----------

def test_validate_normalizes_ticker():
    ticker, start, end, interval = validate_request(" aapl ", "2024-01-01", "2024-06-30", "daily")
    assert ticker == "AAPL"
    assert start == date(2024, 1, 1) and end == date(2024, 6, 30)
    assert interval == "daily"


@pytest.mark.parametrize(
    "args",
    [
        ("", "2024-01-01", "2024-02-01", "daily"),            # empty ticker
        ("AAPL", "2024-01-01", "2024-02-01", "hourly"),       # bad interval
        ("AAPL", "01/01/2024", "2024-02-01", "daily"),        # bad date format
        ("AAPL", "2024-02-01", "2024-01-01", "daily"),        # start after end
        ("AAPL", "2024-01-01", "2024-01-01", "daily"),        # start == end
        ("AAPL", (date.today() + timedelta(days=5)).isoformat(),
         (date.today() + timedelta(days=10)).isoformat(), "daily"),  # future
    ],
)
def test_validate_rejects_bad_input(args):
    with pytest.raises(MarketDataError):
        validate_request(*args)


# ---------- to_records ----------

def test_to_records_is_json_friendly():
    records = to_records(make_prices([100.123456, 101.0]))
    assert records[0]["date"] == "2024-01-01"
    assert records[0]["close"] == 100.1235
    assert set(records[0]) == {"date", "open", "high", "low", "close", "volume"}


# ---------- add_indicators ----------

def test_indicators_have_correct_warmup_and_do_not_mutate():
    df = make_prices(list(range(1, 41)))
    out = add_indicators(df)
    assert "MA7" not in df.columns
    assert out["MA7"].isna().sum() == 6
    assert out["MA30"].isna().sum() == 29
    assert out["MA7"].iloc[-1] == pytest.approx(np.mean(range(34, 41)))


# ---------- compute_metrics ----------

def test_return_and_drawdown():
    m = compute_metrics(make_prices([100, 110, 99]))
    assert m["return_pct"] == -1.0
    assert m["max_drawdown_pct"] == -10.0
    assert m["high"] == 110 and m["low"] == 99
    assert m["best_period"]["return_pct"] == 10.0
    assert m["worst_period"]["return_pct"] == -10.0
    assert m["ma7"] is None and m["ma30"] is None
    assert m["trend_signal"] == "insufficient data"


def test_trend_signals():
    assert compute_metrics(make_prices(list(range(100, 140))))["trend_signal"] == "bullish"
    assert compute_metrics(make_prices(list(range(140, 100, -1))))["trend_signal"] == "bearish"


def test_flat_prices_have_zero_volatility():
    m = compute_metrics(make_prices([50.0] * 40))
    assert m["volatility_annualized_pct"] == 0.0
    assert m["max_drawdown_pct"] == 0.0


def test_volatility_annualization_scales_with_interval():
    df = make_prices([100, 102, 99, 103, 101, 104])
    daily = compute_metrics(df, "daily")["volatility_annualized_pct"]
    monthly = compute_metrics(df, "monthly")["volatility_annualized_pct"]
    assert daily / monthly == pytest.approx(np.sqrt(252 / 12), rel=1e-2)


@pytest.mark.parametrize("bad", [make_prices([100]), pd.DataFrame({"Open": [1, 2]})])
def test_compute_metrics_rejects_bad_frames(bad):
    with pytest.raises(ValueError):
        compute_metrics(bad)


# ---------- build_chart ----------

def test_build_chart_writes_html(tmp_path):
    path = build_chart(make_prices(list(range(100, 140))), "TEST", "daily", tmp_path)
    assert path.exists() and path.suffix == ".html"
    assert path.name == "TEST_2024-01-01_2024-02-23_daily.html"

"""Offline tests for RSI, MACD, crossovers, support/resistance and the summary."""

import json

import numpy as np
import pandas as pd
import pytest

from financial_analyst.technicals import (
    MACD_SIGNAL,
    MACD_SLOW,
    RSI_PERIOD,
    crossovers,
    macd,
    rsi,
    support_resistance,
    technical_summary,
)
from tests.test_analysis import make_prices

RISING = [100 + i for i in range(60)]
FALLING = [160 - i for i in range(60)]


# ---------- rsi ----------

def test_rsi_only_gains_is_100():
    assert rsi(pd.Series(RISING, dtype=float)).iloc[-1] == pytest.approx(100.0)


def test_rsi_only_losses_is_0():
    assert rsi(pd.Series(FALLING, dtype=float)).iloc[-1] == pytest.approx(0.0)


def test_rsi_flat_is_50():
    assert rsi(pd.Series([50.0] * 30)).iloc[-1] == 50.0


def test_rsi_warmup_is_nan():
    out = rsi(pd.Series(RISING[:30], dtype=float))
    assert out.iloc[:RSI_PERIOD].isna().all()      # first `period` rows
    assert out.iloc[RSI_PERIOD:].notna().all()


def test_rsi_stays_between_0_and_100():
    rng = np.random.default_rng(0)
    prices = pd.Series(100 * np.cumprod(1 + rng.normal(0, 0.02, 300)))
    out = rsi(prices).dropna()
    assert out.between(0, 100).all()


# ---------- macd ----------

def test_macd_columns_and_direction():
    up = macd(pd.Series(RISING, dtype=float))
    down = macd(pd.Series(FALLING, dtype=float))
    assert list(up.columns) == ["MACD", "Signal", "Histogram"]
    assert up["MACD"].iloc[-1] > 0         # fast EMA above slow EMA in an uptrend
    assert down["MACD"].iloc[-1] < 0
    assert up["Histogram"].iloc[-1] == pytest.approx(up["MACD"].iloc[-1] - up["Signal"].iloc[-1])


# ---------- crossovers ----------

def _ma_pair(closes):
    s = pd.Series(closes, dtype=float, index=pd.date_range("2024-01-01", periods=len(closes), freq="B"))
    return s.rolling(7).mean(), s.rolling(30).mean()


def test_rise_then_fall_gives_one_death_cross():
    fast, slow = _ma_pair([100 + i for i in range(40)] + [140 - i for i in range(40)])
    events = crossovers(fast, slow)
    assert [e["type"] for e in events] == ["death_cross"]


def test_fall_then_rise_gives_one_golden_cross():
    fast, slow = _ma_pair([140 - i for i in range(40)] + [100 + i for i in range(40)])
    assert [e["type"] for e in crossovers(fast, slow)] == ["golden_cross"]


def test_crossovers_limit_and_order():
    wave = [100 + 10 * np.sin(i / 6) for i in range(300)]
    fast, slow = _ma_pair(wave)
    events = crossovers(fast, slow, limit=3)
    assert len(events) == 3
    dates = [e["date"] for e in events]
    assert dates == sorted(dates)                    # oldest first
    assert all(e["type"] in {"golden_cross", "death_cross"} for e in events)


def test_no_crossovers_when_never_crossing():
    fast, slow = _ma_pair(RISING)
    assert crossovers(fast, slow) == []


# ---------- support_resistance ----------

def test_support_resistance_uses_lookback_window():
    df = make_prices(RISING)                          # High = 1.01 * Close, Low = 0.99 * Close
    out = support_resistance(df, lookback=20)
    last20 = df.tail(20)
    assert out["support"] == round(last20["Low"].min(), 4)
    assert out["resistance"] == round(last20["High"].max(), 4)
    assert out["lookback_periods"] == 20
    close = df["Close"].iloc[-1]
    assert out["distance_to_support_pct"] == round((close / last20["Low"].min() - 1) * 100, 2)


# ---------- technical_summary ----------

def test_summary_uptrend_readings():
    out = technical_summary(make_prices(RISING))
    assert out["rsi"]["reading"] == "overbought"
    assert out["macd"]["reading"] == "bullish momentum"
    assert out["data_points"] == len(RISING)
    json.dumps(out)                                   # JSON-safe


def test_summary_downtrend_readings():
    out = technical_summary(make_prices(FALLING))
    assert out["rsi"]["reading"] == "oversold"
    assert out["macd"]["reading"] == "bearish momentum"


def test_summary_short_history_returns_none_sections():
    out = technical_summary(make_prices(RISING[:20]))   # enough for RSI, not MACD
    assert out["rsi"] is not None
    assert out["macd"] is None
    assert out["ma_crossovers"] == []

    tiny = technical_summary(make_prices(RISING[:5]))
    assert tiny["rsi"] is None and tiny["macd"] is None


def test_summary_macd_threshold():
    n = MACD_SLOW + MACD_SIGNAL
    assert technical_summary(make_prices(RISING[: n - 1]))["macd"] is None
    assert technical_summary(make_prices(RISING[:n]))["macd"] is not None


@pytest.mark.parametrize("bad", [make_prices([100]), make_prices(RISING).drop(columns=["High"])])
def test_summary_rejects_bad_frames(bad):
    with pytest.raises(ValueError):
        technical_summary(bad)

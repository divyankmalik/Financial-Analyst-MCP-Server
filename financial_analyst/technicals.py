"""Technical indicators: RSI, MACD, moving-average crossovers, support and resistance.

All windows count PERIODS, not days: on weekly data, RSI(14) covers 14 weeks.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .analysis import add_indicators
from .data import fetch_price_history

RSI_PERIOD = 14
RSI_OVERBOUGHT = 70
RSI_OVERSOLD = 30

MACD_FAST = 12
MACD_SLOW = 26
MACD_SIGNAL = 9

SR_LOOKBACK = 20      # periods used for support / resistance
MAX_CROSSOVERS = 3    # most recent MA7/MA30 crossovers to report


def rsi(close: pd.Series, period: int = RSI_PERIOD) -> pd.Series:
    """
    Relative Strength Index (0-100): how strong recent gains are compared with
    recent losses. Above 70 is usually read as overbought, below 30 as oversold.

    INPUT   close  : Series of closing prices, oldest first
            period : smoothing window (default 14)
    OUTPUT  Series, same index as close. NaN until `period` changes have been
            seen, i.e. for the first `period` rows.

    Uses Wilder's smoothing, an exponential average with alpha = 1/period.
    Edge cases: only gains -> 100, only losses -> 0, no movement at all -> 50.
    """
    delta = close.astype(float).diff()
    # Split each change into its gain part and its loss part (both >= 0).
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    smooth = dict(alpha=1 / period, adjust=False, min_periods=period)
    avg_gain = gain.ewm(**smooth).mean()
    avg_loss = loss.ewm(**smooth).mean()

    # avg_loss of 0 gives rs = inf, so the formula below already yields 100.
    rs = avg_gain / avg_loss
    out = 100 - 100 / (1 + rs)
    # 0 / 0 (prices never moved) is undefined; 50 means "no pressure either way".
    out = out.mask((avg_gain == 0) & (avg_loss == 0), 50.0)
    return out


def macd(
    close: pd.Series,
    fast: int = MACD_FAST,
    slow: int = MACD_SLOW,
    signal: int = MACD_SIGNAL,
) -> pd.DataFrame:
    """
    Moving Average Convergence Divergence: the gap between a fast and a slow
    exponential moving average (EMA), and how that gap is changing.

    OUTPUT  DataFrame with columns:
              MACD      = EMA(fast) - EMA(slow)
              Signal    = EMA(signal) of MACD
              Histogram = MACD - Signal  (> 0: momentum building upward)
    Values exist from the first row, but they only mean something after about
    slow + signal rows; technical_summary enforces that.
    """
    close = close.astype(float)
    # adjust=False is the standard recursive EMA used by charting tools.
    ema_fast = close.ewm(span=fast, adjust=False).mean()
    ema_slow = close.ewm(span=slow, adjust=False).mean()
    macd_line = ema_fast - ema_slow
    signal_line = macd_line.ewm(span=signal, adjust=False).mean()
    return pd.DataFrame(
        {"MACD": macd_line, "Signal": signal_line, "Histogram": macd_line - signal_line}
    )


def crossovers(fast: pd.Series, slow: pd.Series, limit: int = MAX_CROSSOVERS) -> list[dict]:
    """
    Dates where `fast` crossed `slow` (e.g. MA7 vs MA30).

    OUTPUT  the most recent `limit` crossings, oldest first:
              [{"date": "YYYY-MM-DD", "type": "golden_cross" | "death_cross"}, ...]
            golden_cross: fast moved above slow (often read as bullish)
            death_cross:  fast moved below slow (often read as bearish)
    """
    diff = (fast - slow).dropna()
    # Sign of the gap: +1 above, -1 below. A day exactly equal (0) carries the
    # previous side forward, so touching without crossing isn't counted.
    side = np.sign(diff).replace(0, np.nan).ffill().dropna()
    # The side changes exactly where a crossing happens: +2 up, -2 down.
    change = side.diff()
    crossings = change[change != 0].dropna()

    events = [
        {
            "date": pd.Timestamp(d).strftime("%Y-%m-%d"),
            "type": "golden_cross" if step > 0 else "death_cross",
        }
        for d, step in crossings.items()
    ]
    return events[-limit:] if limit else events


def support_resistance(df: pd.DataFrame, lookback: int = SR_LOOKBACK) -> dict:
    """
    Simple support / resistance: the lowest Low and highest High of the last
    `lookback` periods, and how far the latest close is from each.

    (A deliberately simple version. Real ones look for repeated swing points or
    heavy-volume price levels.)
    """
    recent = df.tail(lookback)
    support = float(recent["Low"].min())
    resistance = float(recent["High"].max())
    close = float(df["Close"].iloc[-1])
    return {
        "lookback_periods": int(len(recent)),
        "support": round(support, 4),
        "resistance": round(resistance, 4),
        "distance_to_support_pct": round((close / support - 1) * 100, 2),
        "distance_to_resistance_pct": round((resistance / close - 1) * 100, 2),
    }


def _round_or_none(value, digits: int) -> float | None:
    return None if pd.isna(value) else round(float(value), digits)


def technical_summary(df: pd.DataFrame) -> dict:
    """
    Combine every indicator into one JSON-safe summary. PURE: no network.

    INPUT   df : price table with Date index and High, Low, Close columns
    OUTPUT  {
              "last_date", "last_close", "data_points",
              "rsi":  {"value", "reading"} or None if fewer than RSI_PERIOD + 1 rows,
              "macd": {"macd", "signal", "histogram", "reading"} or None if fewer
                      than MACD_SLOW + MACD_SIGNAL rows,
              "ma_crossovers": [...]  (empty if none, or too little data for MA30),
              "support_resistance": {...}
            }
    """
    for col in ("High", "Low", "Close"):
        if col not in df.columns:
            raise ValueError(f"DataFrame must contain a {col!r} column")
    if len(df) < 2:
        raise ValueError("Need at least 2 data points for technical indicators")

    close = df["Close"].astype(float)

    # --- RSI ---
    rsi_section = None
    if len(close) >= RSI_PERIOD + 1:
        value = _round_or_none(rsi(close).iloc[-1], 2)
        if value is not None:
            if value > RSI_OVERBOUGHT:
                reading = "overbought"
            elif value < RSI_OVERSOLD:
                reading = "oversold"
            else:
                reading = "neutral"
            rsi_section = {"value": value, "period": RSI_PERIOD, "reading": reading}

    # --- MACD ---
    macd_section = None
    if len(close) >= MACD_SLOW + MACD_SIGNAL:
        last = macd(close).iloc[-1]
        hist = float(last["Histogram"])
        if hist > 0:
            reading = "bullish momentum"
        elif hist < 0:
            reading = "bearish momentum"
        else:
            reading = "neutral"
        macd_section = {
            "macd": round(float(last["MACD"]), 4),
            "signal": round(float(last["Signal"]), 4),
            "histogram": round(hist, 4),
            "reading": reading,
        }

    # --- MA7 / MA30 crossovers (reuses add_indicators) ---
    ind = add_indicators(df)
    cross = crossovers(ind["MA7"], ind["MA30"])

    return {
        "last_date": df.index[-1].strftime("%Y-%m-%d"),
        "last_close": round(float(close.iloc[-1]), 4),
        "data_points": int(len(close)),
        "rsi": rsi_section,
        "macd": macd_section,
        "ma_crossovers": cross,
        "support_resistance": support_resistance(df),
    }


def technical_indicators(
    ticker: str, start_date: str, end_date: str, interval: str = "daily"
) -> dict:
    """Fetch one stock's prices and return its technical_summary."""
    df = fetch_price_history(ticker, start_date, end_date, interval)
    return {
        "ticker": ticker.strip().upper(),
        "interval": interval,
        **technical_summary(df),
    }

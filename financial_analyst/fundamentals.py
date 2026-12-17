"""Company fundamentals: what the company is and how its price compares with its business.

Uses yfinance's `.info`, a different call from the price history. Units checked
against yfinance 1.7.0:
  - revenueGrowth, profitMargins : fractions (0.117 = 11.7%)  -> multiplied by 100
  - dividendYield                : ALREADY a percent (0.32 = 0.32%) -> kept as is
  - debtToEquity                 : the ratio x 100 (84.3 = 0.843)   -> divided by 100
If you upgrade yfinance, re-check these: they have changed between versions.
"""

from __future__ import annotations

import math
from datetime import date

import yfinance as yf

from .data import MarketDataError, clean_ticker


def fetch_info(symbol: str) -> dict:
    """Raw company data from Yahoo. Kept separate so tests can replace it."""
    try:
        return yf.Ticker(symbol).info or {}
    except Exception as exc:
        # Network or Yahoo failure, which is different from "no such company".
        raise RuntimeError(f"Could not fetch company data for {symbol!r}") from exc


def _num(value) -> float | None:
    """A finite float, or None for missing / non-numeric / NaN / infinite values."""
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def _scaled(value, factor: float, digits: int) -> float | None:
    out = _num(value)
    return None if out is None else round(out * factor, digits)


def _first(info: dict, *keys: str):
    """The first of `keys` that has a value in info."""
    for key in keys:
        if info.get(key) not in (None, ""):
            return info[key]
    return None


def _valuation_note(pe_trailing: float | None, pe_forward: float | None) -> str | None:
    """A factual one-liner comparing trailing and forward P/E. No buy/sell language."""
    if pe_trailing is None and pe_forward is not None:
        return "Trailing P/E is unavailable, which often means the company had no profit over the last 12 months."
    if pe_trailing is None or pe_forward is None:
        return None
    if pe_forward < pe_trailing:
        return (
            f"Forward P/E ({pe_forward}) is below trailing P/E ({pe_trailing}): "
            "analysts expect earnings to grow."
        )
    if pe_forward > pe_trailing:
        return (
            f"Forward P/E ({pe_forward}) is above trailing P/E ({pe_trailing}): "
            "analysts expect earnings to shrink."
        )
    return f"Forward and trailing P/E are equal ({pe_trailing}): analysts expect flat earnings."


def get_fundamentals(ticker: str) -> dict:
    """
    Company facts and valuation ratios for one ticker.

    OUTPUT  a JSON-safe dict:
      ticker, name, sector, industry, country,
      market_cap, current_price, week52_high, week52_low,
      pe_trailing, pe_forward, price_to_book,
      revenue_growth_pct, profit_margin_pct, debt_to_equity, dividend_yield_pct,
      valuation_note, missing_fields (keys Yahoo didn't provide), as_of (today)

    RAISES  MarketDataError if Yahoo has no company for this ticker. (yfinance
            doesn't raise for an unknown ticker: it returns an almost empty dict.)
    """
    symbol = clean_ticker(ticker)
    info = fetch_info(symbol)

    name = _first(info, "longName", "shortName")
    market_cap = _num(info.get("marketCap"))
    if name is None and market_cap is None:
        raise MarketDataError(
            f"No company data returned for {symbol}. Check the ticker symbol "
            "(funds and indexes have little or no company data)."
        )

    pe_trailing = _scaled(info.get("trailingPE"), 1, 2)
    pe_forward = _scaled(info.get("forwardPE"), 1, 2)

    facts = {
        "name": name,
        "sector": info.get("sector") or None,
        "industry": info.get("industry") or None,
        "country": info.get("country") or None,
        "market_cap": None if market_cap is None else int(market_cap),
        "current_price": _scaled(_first(info, "currentPrice", "regularMarketPrice"), 1, 4),
        "week52_high": _scaled(info.get("fiftyTwoWeekHigh"), 1, 4),
        "week52_low": _scaled(info.get("fiftyTwoWeekLow"), 1, 4),
        "pe_trailing": pe_trailing,
        "pe_forward": pe_forward,
        "price_to_book": _scaled(info.get("priceToBook"), 1, 2),
        "revenue_growth_pct": _scaled(info.get("revenueGrowth"), 100, 2),
        "profit_margin_pct": _scaled(info.get("profitMargins"), 100, 2),
        "debt_to_equity": _scaled(info.get("debtToEquity"), 0.01, 2),
        "dividend_yield_pct": _scaled(info.get("dividendYield"), 1, 2),
    }

    return {
        "ticker": symbol,
        **facts,
        "valuation_note": _valuation_note(pe_trailing, pe_forward),
        # Tells the LLM which numbers it must not fill in from memory.
        "missing_fields": [key for key, value in facts.items() if value is None],
        "as_of": date.today().isoformat(),
    }

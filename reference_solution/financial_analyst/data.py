"""Market data layer: validate a request and fetch OHLCV price history from Yahoo Finance."""

from __future__ import annotations

from datetime import date, datetime, timedelta

import pandas as pd
import yfinance as yf

# Human-friendly interval names -> yfinance interval codes.
INTERVALS = {"daily": "1d", "weekly": "1wk", "monthly": "1mo"}

# Used to annualize volatility for each interval.
PERIODS_PER_YEAR = {"daily": 252, "weekly": 52, "monthly": 12}

PRICE_COLUMNS = ["Open", "High", "Low", "Close", "Volume"]


class MarketDataError(ValueError):
    """Raised when a request is invalid or the data source returns nothing usable."""


def _parse_date(value: str, name: str) -> date:
    try:
        return datetime.strptime(value, "%Y-%m-%d").date()
    except (TypeError, ValueError):
        raise MarketDataError(f"{name} must be in YYYY-MM-DD format, got {value!r}") from None


def validate_request(
    ticker: str, start_date: str, end_date: str, interval: str
) -> tuple[str, date, date, str]:
    """
    PROBLEM
        Write validate_request(ticker, start_date, end_date, interval) that checks a
        market-data request BEFORE any network call is made, and returns the inputs
        in a normalized form.

    PARAMETERS
        ticker     : str  - stock symbol, e.g. "aapl", " MSFT ". Case/whitespace are not trusted.
        start_date : str  - first day of the window, "YYYY-MM-DD".
        end_date   : str  - last day of the window, "YYYY-MM-DD" (inclusive).
        interval   : str  - one of "daily", "weekly", "monthly".

    RETURNS
        (ticker, start, end, interval) where ticker is stripped + upper-cased and
        start/end are datetime.date objects.

    RAISES  MarketDataError (a ValueError) when:
        - ticker is empty after stripping
        - interval is not one of the three allowed values
        - a date is not in YYYY-MM-DD format
        - start_date is not strictly before end_date
        - start_date is in the future

    EXAMPLE
        validate_request(" aapl ", "2024-01-01", "2024-06-30", "daily")
        -> ("AAPL", date(2024, 1, 1), date(2024, 6, 30), "daily")

    FOLLOW-UP QUESTIONS AN INTERVIEWER MIGHT ASK
        - Why validate before fetching?  (Fail fast, cheap, clear error for the LLM to self-correct.)
        - Why a custom exception type?   (Callers can tell "bad input" apart from bugs.)
    """
    ticker = (ticker or "").strip().upper()
    if not ticker:
        raise MarketDataError("ticker must be a non-empty string, e.g. 'AAPL'")
    if interval not in INTERVALS:
        raise MarketDataError(f"interval must be one of {sorted(INTERVALS)}, got {interval!r}")

    start = _parse_date(start_date, "start_date")
    end = _parse_date(end_date, "end_date")
    if start >= end:
        raise MarketDataError(f"start_date ({start}) must be before end_date ({end})")
    if start > date.today():
        raise MarketDataError(f"start_date ({start}) is in the future")
    return ticker, start, end, interval


def fetch_price_history(
    ticker: str, start_date: str, end_date: str, interval: str = "daily"
) -> pd.DataFrame:
    """
    PROBLEM
        Write fetch_price_history(ticker, start_date, end_date, interval) that returns
        clean historical price data for one stock from Yahoo Finance.

    PARAMETERS
        ticker     : str - stock symbol, e.g. "AAPL".
        start_date : str - "YYYY-MM-DD", inclusive.
        end_date   : str - "YYYY-MM-DD", inclusive.
        interval   : str - "daily" | "weekly" | "monthly" (default "daily").

    RETURNS
        pandas.DataFrame
            index   : "Date" (timezone-naive DatetimeIndex, ascending)
            columns : Open, High, Low, Close, Volume
        Prices are split/dividend adjusted (auto_adjust=True) so returns are comparable
        across corporate actions. Rows with a missing Close are dropped.

    RAISES
        MarketDataError if the inputs are invalid (see validate_request) or if the
        source returns no rows (bad ticker, market closed for the whole window, etc.).

    EDGE CASES TO HANDLE
        - yfinance treats `end` as EXCLUSIVE -> add one day so end_date is inclusive.
        - yfinance returns a timezone-aware index -> strip tz so dates serialize cleanly.
        - Empty result must be an explicit error, not a silent empty table.

    EXAMPLE
        df = fetch_price_history("AAPL", "2024-01-01", "2024-03-31", "weekly")
        df.columns -> ["Open", "High", "Low", "Close", "Volume"]
    """
    ticker, start, end, interval = validate_request(ticker, start_date, end_date, interval)

    df = yf.Ticker(ticker).history(
        start=start.isoformat(),
        end=(end + timedelta(days=1)).isoformat(),
        interval=INTERVALS[interval],
        auto_adjust=True,
    )
    if df is None or df.empty:
        raise MarketDataError(
            f"No price data returned for {ticker} between {start} and {end}. "
            "Check the ticker symbol and date range."
        )

    df = df[PRICE_COLUMNS].dropna(subset=["Close"])
    df.index = pd.to_datetime(df.index)
    if df.index.tz is not None:
        df.index = df.index.tz_localize(None)
    df.index.name = "Date"
    return df.sort_index()


def to_records(df: pd.DataFrame) -> list[dict]:
    """
    PROBLEM
        Write to_records(df) that converts a price DataFrame into a JSON-serializable
        list of dicts the LLM can read.

    PARAMETERS
        df : pandas.DataFrame - output of fetch_price_history (Date index + OHLCV columns).

    RETURNS
        list[dict], one per row, oldest first, e.g.
            [{"date": "2024-01-02", "open": 187.15, "high": 188.44, "low": 183.89,
              "close": 185.64, "volume": 82488700}, ...]
        - dates are "YYYY-MM-DD" strings (datetime objects are not JSON-serializable)
        - keys are lower-case
        - prices rounded to 4 decimals to keep the payload small
    """
    out = df.reset_index()
    out["Date"] = out["Date"].dt.strftime("%Y-%m-%d")
    out.columns = [c.lower() for c in out.columns]
    return out.round(4).to_dict(orient="records")

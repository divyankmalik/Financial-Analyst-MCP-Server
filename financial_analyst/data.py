"""Market data layer: validate a request and fetch OHLCV price history from Yahoo Finance.

YOUR TASK: implement every function that currently raises NotImplementedError.
Check your work with:   .venv\\Scripts\\python -m pytest
"""

from __future__ import annotations

from datetime import date, datetime, timedelta

import pandas as pd
import yfinance as yf

# Given: human-friendly interval names -> yfinance interval codes.
INTERVALS = {"daily": "1d", "weekly": "1wk", "monthly": "1mo"}

# Given: number of periods in one year, per interval (used to annualize volatility).
PERIODS_PER_YEAR = {"daily": 252, "weekly": 52, "monthly": 12}

# Given: the only columns we keep from the data source.
PRICE_COLUMNS = ["Open", "High", "Low", "Close", "Volume"]


class MarketDataError(ValueError):
    """Raised when a request is invalid or the data source returns nothing usable."""


def _parse_date(value: str, name: str) -> date:
    """
    QUESTION
        Implement _parse_date(value, name). It converts a date string into a
        datetime.date object.

    INPUT
        value : str - the date string to parse, expected format "YYYY-MM-DD".
        name  : str - the name of the argument being parsed (e.g. "start_date").
                      Use it in the error message so the caller knows WHICH date is wrong.

    OUTPUT
        datetime.date

    REQUIREMENTS
        - Accept ONLY the format YYYY-MM-DD.
        - If value is not a string, or is in any other format, raise MarketDataError.
          The message must include `name` and the bad value.

    EXAMPLES
        _parse_date("2024-03-15", "start_date")  -> date(2024, 3, 15)
        _parse_date("03/15/2024", "start_date")  -> MarketDataError(
            "start_date must be in YYYY-MM-DD format, got '03/15/2024'")
        _parse_date(None, "end_date")             -> MarketDataError(...)
        _parse_date("2024-02-30", "end_date")     -> MarketDataError(...)   # not a real day

    FOLLOW-UP
        - Which exceptions can datetime.strptime raise, and for which inputs?
        - Why might you use `raise ... from None` here?
    """
    raise NotImplementedError


def validate_request(
    ticker: str, start_date: str, end_date: str, interval: str
) -> tuple[str, date, date, str]:
    """
    QUESTION
        Implement validate_request(ticker, start_date, end_date, interval).
        It checks a market-data request BEFORE any network call is made, and
        returns the inputs in a cleaned-up (normalized) form.

    INPUT
        ticker     : str - stock symbol. Don't trust its case or whitespace:
                           "aapl", " MSFT ", "Tsla" are all valid.
        start_date : str - first day of the window, "YYYY-MM-DD".
        end_date   : str - last day of the window, "YYYY-MM-DD" (inclusive).
        interval   : str - must be one of the keys of INTERVALS.

    OUTPUT
        A tuple (ticker, start, end, interval), where:
            ticker   : str            - stripped of whitespace and upper-cased
            start    : datetime.date
            end      : datetime.date
            interval : str            - unchanged

    REQUIREMENTS - raise MarketDataError with a helpful message when:
        1. ticker is None or empty (after stripping whitespace)
        2. interval is not "daily", "weekly" or "monthly"
        3. either date is not in YYYY-MM-DD format   (use _parse_date)
        4. start_date is not STRICTLY before end_date (equal is also an error)
        5. start_date is in the future

    EXAMPLES
        validate_request(" aapl ", "2024-01-01", "2024-06-30", "daily")
            -> ("AAPL", date(2024, 1, 1), date(2024, 6, 30), "daily")
        validate_request("AAPL", "2024-01-01", "2024-02-01", "hourly")   -> MarketDataError
        validate_request("AAPL", "2024-02-01", "2024-01-01", "daily")    -> MarketDataError
        validate_request("",     "2024-01-01", "2024-02-01", "daily")    -> MarketDataError

    FOLLOW-UP
        - Why validate before calling the data API instead of letting the API fail?
        - Why define a custom exception class instead of raising a plain ValueError?
        - The caller here is an LLM, not a human. How should that affect your error messages?
    """
    raise NotImplementedError


def fetch_price_history(
    ticker: str, start_date: str, end_date: str, interval: str = "daily"
) -> pd.DataFrame:
    """
    QUESTION
        Implement fetch_price_history(ticker, start_date, end_date, interval).
        It returns clean historical price data for one stock from Yahoo Finance,
        using the `yfinance` library.

    INPUT
        ticker     : str - stock symbol, e.g. "AAPL".
        start_date : str - "YYYY-MM-DD", INCLUSIVE.
        end_date   : str - "YYYY-MM-DD", INCLUSIVE.
        interval   : str - "daily" | "weekly" | "monthly"  (default "daily").

    OUTPUT
        pandas.DataFrame
            index   : DatetimeIndex named "Date", timezone-naive, sorted ascending
            columns : exactly ["Open", "High", "Low", "Close", "Volume"]

    REQUIREMENTS
        1. Validate the inputs first (reuse validate_request).
        2. Fetch with yf.Ticker(symbol).history(start=..., end=..., interval=..., auto_adjust=...).
           Map the interval through INTERVALS.
        3. Prices must be adjusted for stock splits and dividends.
        4. The caller's end_date must be INCLUDED in the result.
        5. If the source returns no rows, raise MarketDataError with a message that
           names the ticker and the date range.
        6. Keep only PRICE_COLUMNS, and drop rows where Close is missing.
        7. The index must be timezone-naive, named "Date", and sorted.

    EDGE CASES (look these up in the yfinance docs / try them in a REPL)
        - Is yfinance's `end` parameter inclusive or exclusive?
        - What timezone does the returned index have?
        - What does yfinance return for a ticker that doesn't exist, like "ZZZNOTREAL"?
        - What happens if the whole window falls on a weekend or holiday?

    EXAMPLE
        df = fetch_price_history("AAPL", "2024-01-01", "2024-03-31", "weekly")
        list(df.columns)  -> ["Open", "High", "Low", "Close", "Volume"]
        df.index.name     -> "Date"
        df.index.tz       -> None

    FOLLOW-UP
        - Why use adjusted prices? What would a 4-for-1 split do to your return
          calculation if you didn't?
        - Why return a DataFrame here instead of JSON?
        - How would you change this so you can swap Yahoo for Finnhub or Alpha Vantage?
        - How would you avoid downloading the same data twice? (caching)
    """
    raise NotImplementedError


def to_records(df: pd.DataFrame) -> list[dict]:
    """
    QUESTION
        Implement to_records(df). It converts a price DataFrame into a
        JSON-serializable list of dicts that can be sent to an LLM.

    INPUT
        df : pandas.DataFrame - the output of fetch_price_history
                                (Date index + Open/High/Low/Close/Volume columns).

    OUTPUT
        list[dict], one dict per row, oldest first.

    REQUIREMENTS
        - The date becomes a key "date" with a "YYYY-MM-DD" string value.
        - All keys are lower-case: date, open, high, low, close, volume.
        - Round prices to 4 decimal places.
        - The result must pass json.dumps() with no errors.
        - Do not modify the input DataFrame.

    EXAMPLE
        Input (index "Date"):
            Date        Open        High    Low     Close       Volume
            2024-01-02  187.150012  188.44  183.89  185.640001  82488700

        Output:
            [{"date": "2024-01-02", "open": 187.15, "high": 188.44, "low": 183.89,
              "close": 185.64, "volume": 82488700}]

    FOLLOW-UP
        - Why can't you json.dumps() a pandas Timestamp or a numpy.int64 directly?
        - Why round at all? (Think about the LLM's context window and token cost.)
        - If someone asks for 10 years of daily data, how big is the result?
          What would you do about it?
    """
    raise NotImplementedError

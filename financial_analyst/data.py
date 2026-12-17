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
    # Reject None and empty strings up front.
    if not value or not name:
        raise MarketDataError(f"empty value or name given. The name and value received are {name} and {value}")

    # Only the two date arguments are expected as labels.
    if name not in ["start_date","end_date"]:
        raise MarketDataError("Invalid name error")
    try:
        # strptime checks the format and that the day is real (no Feb 30);
        # .date() drops the time part, since it returns a datetime.
        return datetime.strptime(value, "%Y-%m-%d").date()
    # ValueError: wrong format or impossible date. TypeError: value isn't a string.
    
    except (ValueError, TypeError):
        raise MarketDataError(f"{name} must be in YYYY-MM-DD format, got {value}")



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
    
    # `or ""` turns None into an empty string, so .strip() can't crash on it.
    ticker = (ticker or "").strip().upper()

    # An empty string is falsy, so this catches None, "" and "   ".
    if not ticker:
        raise MarketDataError(f"The ticker provided is empty. Please enter your ticker value")
    # `in` on a dict checks its keys: daily, weekly, monthly.
    if interval not in INTERVALS:
        raise MarketDataError(f"interval must be daily, weekly or monthly, got {interval!r}")

    # Convert both strings to date objects so they can be compared below.
    starting_date = _parse_date(start_date, "start_date")
    ending_date = _parse_date(end_date, "end_date")

    # A window starting in the future can't have any price data yet.
    if starting_date > date.today():
        raise MarketDataError(f"start_date ({starting_date}) is in the future")




    # Start must be strictly before end, so equal dates are rejected too.
    if not starting_date < ending_date:
        raise MarketDataError(f"The start_date is either equal to or greater than end_date")

    # Everything is checked: return the cleaned-up values.
    return (ticker, starting_date, ending_date, interval)


    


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
    # Check the inputs first, so a bad request never reaches the network.
    ticker, start, end, interval = validate_request(ticker, start_date, end_date, interval)

    try:
        df = yf.Ticker(ticker).history(
            start=start.isoformat(),
            # yfinance's end is exclusive, so add a day to include end_date.
            end=(end + timedelta(days=1)).isoformat(),
            # Translate our name to Yahoo's code, e.g. "weekly" -> "1wk".
            interval=INTERVALS[interval],
            # Adjust for splits and dividends, so a split doesn't look like a crash.
            auto_adjust=True,
        )
    # A network or Yahoo failure, which is different from bad input.
    except Exception as e:
        raise RuntimeError(f"Could not fetch data for {ticker!r}") from e

    # A fake ticker or a window with no trading days gives an empty table, not an error.
    if df.empty:
        raise MarketDataError(
            f"No price data returned for {ticker} between {start} and {end}. "
            "Check the ticker symbol and date range."
        )

    # Keep only the five price columns, and drop rows with no closing price.
    df = df[PRICE_COLUMNS].dropna(subset=["Close"])
    # Make sure the index holds real dates.
    df.index = pd.to_datetime(df.index)
    # Yahoo's dates carry a timezone: remove it so they serialize cleanly.
    if df.index.tz is not None:
        df.index = df.index.tz_localize(None)
    # to_records relies on this name.
    df.index.name = "Date"
    # Oldest to newest, which the rolling calculations depend on.
    return df.sort_index()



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
    # Move the Date index into a regular column. This makes a new table, so the
    # caller's df isn't modified.
    out = df.reset_index()
    # Timestamps can't go into JSON, so turn the dates into "YYYY-MM-DD" text.
    out["Date"] = out["Date"].dt.strftime("%Y-%m-%d")
    # Date, Open, ... -> date, open, ...
    out.columns = [c.lower() for c in out.columns]
    # Round to keep the payload small, then build one dict per row.
    return out.round(4).to_dict(orient="records")


# =====================================================================
# MULTI-TICKER HELPERS (used by compare_stocks and benchmark_stock)
# =====================================================================


def clean_ticker(ticker: str) -> str:
    """
    QUESTION
        Implement clean_ticker(ticker). It normalizes one ticker symbol.

    INPUT
        ticker : str - e.g. " aapl ", "Msft". May be None.

    OUTPUT
        str - stripped of whitespace and upper-cased, e.g. "AAPL".

    REQUIREMENTS
        - None, "" and "   " raise MarketDataError with a helpful message.

    EXAMPLES
        clean_ticker(" aapl ")  -> "AAPL"
        clean_ticker(None)      -> MarketDataError
        clean_ticker("   ")     -> MarketDataError

    OPTIONAL REFACTOR
        validate_request does the same thing in its first lines. Once this
        works, make validate_request call clean_ticker, so the rule lives in
        one place.
    """
    # `or ""` turns None into an empty string, so .strip() can't crash on it.
    symbol = (ticker or "").strip().upper()
    if not symbol:
        raise MarketDataError("ticker must be a non-empty string, e.g. 'AAPL'")
    return symbol


def fetch_many(
    tickers: list[str], start_date: str, end_date: str, interval: str = "daily"
) -> tuple[dict[str, pd.DataFrame], dict[str, str]]:
    """
    QUESTION
        Implement fetch_many(tickers, start_date, end_date, interval). It fetches
        price history for several tickers, and keeps going when one of them fails.

    INPUT
        tickers    : list[str] - e.g. ["aapl", "MSFT", "TYPO"]
        start_date, end_date, interval : same as fetch_price_history

    OUTPUT
        A tuple (frames, errors):
            frames : dict[str, DataFrame] - cleaned ticker -> fetch_price_history result,
                                            in the order the tickers were given
            errors : dict[str, str]       - ticker -> error message, for every failure

    REQUIREMENTS
        1. Clean each ticker with clean_ticker. If cleaning fails, record the
           error under str(ticker) and move on.
        2. Skip duplicates after cleaning: ["aapl", "AAPL"] is fetched once.
        3. Call fetch_price_history for each. If it raises MarketDataError, record
           str(exc) under the ticker and move on. Do NOT catch other exceptions.
        4. Never raise because one ticker failed.

    EXAMPLE
        frames, errors = fetch_many(["aapl", "MSFT", "AAPL", "TYPO"], "2025-01-01", "2025-06-30")
        list(frames)  -> ["AAPL", "MSFT"]
        list(errors)  -> ["TYPO"]

    FOLLOW-UP
        - Why return the errors instead of raising on the first failure?
        - Why preserve the order the user gave?
        - This makes one network request per ticker. How could yf.download help?
    """
    frames: dict[str, pd.DataFrame] = {}
    errors: dict[str, str] = {}

    for raw in tickers:
        # A blank or None ticker is recorded under its original value.
        try:
            symbol = clean_ticker(raw)
        except MarketDataError as exc:
            errors[str(raw)] = str(exc)
            continue

        # "aapl" and "AAPL" are the same stock: fetch it once.
        if symbol in frames or symbol in errors:
            continue

        # One bad ticker shouldn't stop the others, so record it and move on.
        # Only MarketDataError is caught: anything else is a real bug.
        try:
            frames[symbol] = fetch_price_history(symbol, start_date, end_date, interval)
        except MarketDataError as exc:
            errors[symbol] = str(exc)

    return frames, errors


def align_closes(frames: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """
    QUESTION
        Implement align_closes(frames). It puts several stocks' closing prices
        side by side, on the dates they ALL traded.

    INPUT
        frames : dict[str, DataFrame] - ticker -> price table with a "Close" column
                                        and a Date index (output of fetch_many)

    OUTPUT
        pandas.DataFrame
            columns : one per ticker, in the same order as frames
            index   : only the dates present in EVERY frame, sorted ascending
            values  : that ticker's Close on that date

    REQUIREMENTS
        - Rows where any ticker is missing a price are dropped.
        - Do not modify the input frames.

    EXAMPLE
        frames["A"] has 2024-01-01, 2024-01-02, 2024-01-03
        frames["B"] has             2024-01-02, 2024-01-03, 2024-01-04
        align_closes(frames) -> rows 2024-01-02 and 2024-01-03, columns ["A", "B"]

    HINT
        pd.concat({...}, axis=1) lines up Series by their index.

    FOLLOW-UP
        - Why would two stocks have different trading days?
        - What goes wrong in a correlation or beta if the dates don't line up?
    """
    # concat lines the Close columns up by date (the index); a date missing from
    # one stock becomes NaN there, and dropna() keeps only dates ALL stocks traded.
    closes = pd.concat({symbol: df["Close"] for symbol, df in frames.items()}, axis=1)
    return closes.dropna().sort_index()

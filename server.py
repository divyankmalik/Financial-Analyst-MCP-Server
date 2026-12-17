"""MCP server exposing six tools: fetch_market_data, analyze_stock, compare_stocks,
benchmark_stock, technical_indicators and company_fundamentals.

Run directly (stdio transport):   python server.py
Inspect with the MCP dev UI:      mcp dev server.py

YOUR TASK: implement _load, fetch_market_data and analyze_stock.

NOTE: the docstring of each @mcp.tool function is NOT a comment for you. It is
the tool description the LLM reads, so keep it short and accurate. The
interview-style instructions are in the # comments above each function.
"""

from __future__ import annotations

from pathlib import Path

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError

from financial_analyst import comparison, fundamentals, technicals
from financial_analyst.analysis import build_chart, compute_metrics
from financial_analyst.data import fetch_price_history, to_records

# Given: Claude Desktop / Cursor start this server from an unknown working
# directory, so save charts next to this file, not in the CWD.
CHART_DIR = Path(__file__).resolve().parent / "charts"

# Given: the most price rows one tool response may contain.
MAX_ROWS = 500

mcp = MCPServer(
    "financial-analyst",
    instructions=(
        "Financial analyst tools. Use analyze_stock for one stock's summary and trend; "
        "compare_stocks for 2-5 stocks side by side; benchmark_stock to check a stock "
        "against the market; technical_indicators for RSI, MACD, crossovers and "
        "support/resistance; company_fundamentals for company facts and valuation "
        "(P/E, margins, debt); fetch_market_data only when raw prices are needed. "
        "Report only numbers the tools return - never invent prices or metrics, and "
        "say so when a field is listed in missing_fields."
    ),
)


# ---------------------------------------------------------------------------
# QUESTION
#     Implement _load(ticker, start_date, end_date, interval). It is a wrapper
#     around fetch_price_history that both tools use.
#
# INPUT
#     Same four arguments as fetch_price_history.
#
# OUTPUT
#     The DataFrame returned by fetch_price_history.
#
# REQUIREMENTS
#     - If fetch_price_history raises a ValueError (MarketDataError is a
#       subclass), re-raise it as ToolError with the SAME message. Keep the
#       original exception chained.
#     - Do NOT catch any other exception types.
#
# WHY THIS EXISTS (understand this, it's a great interview point)
#     In MCP SDK 2.x, if a tool raises an ordinary exception, the client only
#     sees "Error executing tool X". The real message is hidden on purpose so
#     internal details don't leak. A ToolError means "this message is safe to
#     show", so the LLM sees e.g. "interval must be one of [...]" and can retry
#     with fixed arguments.
#
# FOLLOW-UP
#     - Why convert only ValueError, and not every Exception?
#     - What does `raise X from exc` do, and why keep the chain?
# ---------------------------------------------------------------------------
def _load(ticker: str, start_date: str, end_date: str, interval: str):
    try:
        return fetch_price_history(ticker, start_date, end_date, interval)
    except ValueError as exc:
        raise ToolError(str(exc)) from exc




# ---------------------------------------------------------------------------
# QUESTION
#     Implement the MCP tool fetch_market_data(ticker, start_date, end_date, interval).
#     It returns raw price data in a form the LLM can read.
#
# INPUT
#     ticker     : str - e.g. "AAPL"
#     start_date : str - "YYYY-MM-DD", inclusive
#     end_date   : str - "YYYY-MM-DD", inclusive
#     interval   : str - "daily" | "weekly" | "monthly", default "daily"
#
# OUTPUT - a dict with exactly these keys:
#     ticker               : str  - upper-cased, stripped
#     interval             : str
#     first_date           : str  - "YYYY-MM-DD" of the first row RETURNED
#     last_date            : str  - "YYYY-MM-DD" of the last row RETURNED
#     row_count            : int  - number of rows returned
#     total_rows_available : int  - number of rows before any truncation
#     truncated            : bool - True if rows were dropped
#     prices               : list[dict] - built with to_records
#
# REQUIREMENTS
#     - Load the data with _load (so bad input reaches the LLM as a readable error).
#     - If there are more than MAX_ROWS rows, keep only the MOST RECENT MAX_ROWS
#       and set truncated=True.
#
# EXAMPLE
#     fetch_market_data("aapl", "2025-01-01", "2025-03-31", "weekly")
#     -> {"ticker": "AAPL", "interval": "weekly", "first_date": "2025-01-01",
#         "last_date": "2025-03-26", "row_count": 13, "total_rows_available": 13,
#         "truncated": False, "prices": [{"date": "2025-01-01", "open": ..., ...}, ...]}
#
#     fetch_market_data("SPY", "2018-01-01", "2025-12-31")   # about 2000 daily rows
#     -> row_count 500, total_rows_available 2011, truncated True
#
# FOLLOW-UP
#     - Why cap the number of rows at all?
#     - Why keep the MOST RECENT rows instead of the oldest?
#     - Instead of truncating, what else could you do? (raise an error, downsample,
#       paginate) What are the trade-offs?
# ---------------------------------------------------------------------------
@mcp.tool()
def fetch_market_data(
    ticker: str, start_date: str, end_date: str, interval: str = "daily"
) -> dict:
    """Fetch historical OHLCV price data for a stock from Yahoo Finance.

    Args:
        ticker: Stock symbol, e.g. "AAPL".
        start_date: First date, YYYY-MM-DD (inclusive).
        end_date: Last date, YYYY-MM-DD (inclusive).
        interval: "daily", "weekly", or "monthly".

    Returns a dict with ticker, interval, the actual first/last trading dates,
    row_count, a `truncated` flag, and `prices` (list of {date, open, high, low,
    close, volume}). If more than 500 rows match, only the most recent 500 are
    returned and `truncated` is true - use a coarser interval for long ranges.
    """
    # Bad input becomes a ToolError the LLM can read and fix.
    df = _load(ticker, start_date, end_date, interval)

    # Keep the response small enough for the LLM's context window: if there are
    # too many rows, keep only the most recent ones (usually the most relevant).
    total = len(df)
    truncated = total > MAX_ROWS
    if truncated:
        df = df.tail(MAX_ROWS)

    return {
        "ticker": ticker.strip().upper(),
        "interval": interval,
        # Dates of the rows actually returned, which can differ from the request
        # (weekends, holidays, truncation).
        "first_date": df.index[0].strftime("%Y-%m-%d"),
        "last_date": df.index[-1].strftime("%Y-%m-%d"),
        "row_count": len(df),
        "total_rows_available": total,
        # Tells the LLM data was cut, so it can ask for a weekly/monthly interval.
        "truncated": truncated,
        "prices": to_records(df),
    }


# ---------------------------------------------------------------------------
# QUESTION
#     Implement the MCP tool analyze_stock(ticker, start_date, end_date, interval).
#     It is the "analyst": it fetches the data, computes metrics, saves a chart,
#     and returns a short summary.
#
# INPUT
#     Same four arguments as fetch_market_data.
#
# OUTPUT - a dict with exactly these keys:
#     ticker     : str  - upper-cased, stripped
#     interval   : str
#     first_date : str  - "YYYY-MM-DD" of the first trading day in the data
#     last_date  : str  - "YYYY-MM-DD" of the last trading day in the data
#     metrics    : dict - the output of compute_metrics
#     chart_path : str  - absolute path of the HTML chart from build_chart, saved in CHART_DIR
#
# REQUIREMENTS
#     - Load the data with _load.
#     - If compute_metrics raises ValueError (e.g. only 1 trading day in the
#       window), re-raise it as ToolError, the same way _load does.
#     - Return the chart path as a str, not a Path (a Path isn't JSON).
#     - Do NOT include the raw price rows in the response.
#
# EXAMPLE
#     analyze_stock("MSFT", "2025-01-01", "2025-06-30")
#     -> {"ticker": "MSFT", "interval": "daily", "first_date": "2025-01-02",
#         "last_date": "2025-06-30",
#         "metrics": {"return_pct": 19.29, "volatility_annualized_pct": 29.79,
#                     "max_drawdown_pct": -20.56, "trend_signal": "bullish", ...},
#         "chart_path": "C:\\...\\charts\\MSFT_2025-01-02_2025-06-30_daily.html"}
#
# FOLLOW-UP (design)
#     - Why does this tool fetch its own data instead of taking the output of
#       fetch_market_data as an argument? (Think about tokens, and whether the
#       LLM could copy numbers wrongly.)
#     - Why is first_date "2025-01-02" when start_date was "2025-01-01"?
#     - How would you show the chart inside the chat instead of saving a file?
# ---------------------------------------------------------------------------
@mcp.tool()
def analyze_stock(
    ticker: str, start_date: str, end_date: str, interval: str = "daily"
) -> dict:
    """Analyze a stock over a date range and save an interactive price chart.

    Args:
        ticker: Stock symbol, e.g. "AAPL".
        start_date: First date, YYYY-MM-DD (inclusive).
        end_date: Last date, YYYY-MM-DD (inclusive).
        interval: "daily", "weekly", or "monthly".

    Returns a summary dict: start/end price, return_pct, high/low with dates,
    latest 7- and 30-period moving averages, annualized volatility %, max
    drawdown %, best/worst single period, a trend_signal
    (bullish/bearish/mixed/insufficient data), and chart_path (an HTML file).
    Base any commentary on these numbers only.
    """
    # Bad input becomes a ToolError the LLM can read and fix.
    df = _load(ticker, start_date, end_date, interval)
    symbol = ticker.strip().upper()

    # compute_metrics raises ValueError if there's too little data (e.g. a window
    # with only one trading day). Convert it the same way _load does.
    try:
        metrics = compute_metrics(df, interval)
    except ValueError as exc:
        raise ToolError(str(exc)) from exc

    # Saved next to server.py (CHART_DIR), whatever folder the server was started from.
    chart_path = build_chart(df, symbol, interval, CHART_DIR)

    # Only the summary goes back to the LLM, not the raw price rows: that keeps the
    # response small and leaves no numbers for the model to copy wrongly.
    return {
        "ticker": symbol,
        "interval": interval,
        "first_date": df.index[0].strftime("%Y-%m-%d"),
        "last_date": df.index[-1].strftime("%Y-%m-%d"),
        "metrics": metrics,
        # A Path object can't go into JSON, so send it as text.
        "chart_path": str(chart_path),
    }


# ---------------------------------------------------------------------------
# QUESTION
#     Implement the MCP tool compare_stocks(tickers, start_date, end_date, interval).
#
# REQUIREMENTS
#     - Call comparison.compare_stocks(...) and pass out_dir=CHART_DIR, so charts
#       are saved next to this file.
#     - Convert ValueError (MarketDataError included) to ToolError with the same
#       message, chained with `from exc` - the same pattern as _load.
#     - Return the dict unchanged.
#
# FOLLOW-UP
#     - The type hint `list[str]` becomes part of the tool's JSON schema. What does
#       the AI see for this parameter?
#     - Why does the docstring below say when NOT to use this tool?
# ---------------------------------------------------------------------------
@mcp.tool()
def compare_stocks(
    tickers: list[str], start_date: str, end_date: str, interval: str = "daily"
) -> dict:
    """Compare 2-5 stocks over the same date range and save one chart of them.

    Args:
        tickers: 2 to 5 stock symbols, e.g. ["AAPL", "MSFT", "NVDA"].
        start_date: First date, YYYY-MM-DD (inclusive).
        end_date: Last date, YYYY-MM-DD (inclusive).
        interval: "daily", "weekly", or "monthly".

    Returns, for each ticker: return_pct, annualized volatility %, max drawdown %,
    Sharpe ratio and trend_signal; rankings by return, Sharpe and drawdown; the
    date range all tickers share; `errors` for any symbol that could not be
    fetched; and chart_path (an HTML chart with every stock starting at 100).
    For a single stock, use analyze_stock instead.
    """
    # Bad input (wrong ticker count, no data, bad dates) becomes a ToolError the LLM
    # can read and fix. Charts go next to this file, whatever the working directory.
    try:
        return comparison.compare_stocks(
            tickers, start_date, end_date, interval, out_dir=CHART_DIR
        )
    except ValueError as exc:  # includes MarketDataError
        raise ToolError(str(exc)) from exc


# ---------------------------------------------------------------------------
# QUESTION
#     Implement the MCP tool benchmark_stock(ticker, start_date, end_date,
#     interval, benchmark).
#
# REQUIREMENTS
#     - Call comparison.benchmark_stock(...).
#     - Convert ValueError (MarketDataError included) to ToolError, as above.
#     - Return the dict unchanged.
#
# FOLLOW-UP
#     - benchmark has a default of "SPY". When should the AI override it?
# ---------------------------------------------------------------------------
@mcp.tool()
def benchmark_stock(
    ticker: str,
    start_date: str,
    end_date: str,
    interval: str = "daily",
    benchmark: str = "SPY",
) -> dict:
    """Compare one stock against a market benchmark (default SPY, the S&P 500).

    Args:
        ticker: Stock symbol, e.g. "TSLA".
        start_date: First date, YYYY-MM-DD (inclusive).
        end_date: Last date, YYYY-MM-DD (inclusive).
        interval: "daily", "weekly", or "monthly".
        benchmark: Benchmark symbol. Default "SPY"; e.g. "QQQ" for tech.

    Returns stock and benchmark return %, excess return %, beat_benchmark,
    beta (how strongly the stock moves with the market), annualized alpha %,
    correlation, r_squared, tracking error % and a plain-language beta_label.
    Use when asked whether a stock beat or tracks the market.
    """
    try:
        return comparison.benchmark_stock(
            ticker, start_date, end_date, interval, benchmark=benchmark
        )
    except ValueError as exc:  # includes MarketDataError
        raise ToolError(str(exc)) from exc


@mcp.tool()
def technical_indicators(
    ticker: str, start_date: str, end_date: str, interval: str = "daily"
) -> dict:
    """Technical indicators for one stock: RSI, MACD, MA7/MA30 crossovers, and
    support/resistance.

    Args:
        ticker: Stock symbol, e.g. "NVDA".
        start_date: First date, YYYY-MM-DD (inclusive).
        end_date: Last date, YYYY-MM-DD (inclusive).
        interval: "daily", "weekly", or "monthly".

    Returns rsi {value, reading: overbought/oversold/neutral}, macd {macd, signal,
    histogram, reading: bullish/bearish momentum}, the most recent ma_crossovers
    (golden_cross / death_cross with dates), and support/resistance levels with
    the % distance from the last close. Indicators are computed as of end_date.
    Use a window of at least ~3 months of daily data: RSI needs 15 periods and
    MACD 35, otherwise that section is null. These are signals, not advice.
    """
    try:
        return technicals.technical_indicators(ticker, start_date, end_date, interval)
    except ValueError as exc:  # includes MarketDataError
        raise ToolError(str(exc)) from exc


@mcp.tool()
def company_fundamentals(ticker: str) -> dict:
    """Company facts and valuation ratios (current, not historical).

    Args:
        ticker: Stock symbol, e.g. "AAPL".

    Returns name, sector, industry, country, market_cap, current_price, 52-week
    high/low, trailing and forward P/E, price_to_book, revenue_growth_pct,
    profit_margin_pct, debt_to_equity (a ratio, e.g. 0.84), dividend_yield_pct,
    a factual valuation_note, and missing_fields: values Yahoo did not provide,
    which must not be guessed. For price performance, use analyze_stock.
    """
    try:
        return fundamentals.get_fundamentals(ticker)
    except ValueError as exc:  # includes MarketDataError
        raise ToolError(str(exc)) from exc


if __name__ == "__main__":
    mcp.run()

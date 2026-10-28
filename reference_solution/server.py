"""MCP server exposing two tools: fetch_market_data and analyze_stock.

Run directly (stdio transport):   python server.py
Inspect with the MCP dev UI:      mcp dev server.py
"""

from __future__ import annotations

from pathlib import Path

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError

from financial_analyst.analysis import build_chart, compute_metrics
from financial_analyst.data import fetch_price_history, to_records

# Claude Desktop / Cursor launch the server from an arbitrary working directory,
# so anchor output paths to this file rather than the CWD.
CHART_DIR = Path(__file__).resolve().parent / "charts"

# Keep tool responses small enough for an LLM context window.
MAX_ROWS = 500

mcp = MCPServer(
    "financial-analyst",
    instructions=(
        "Financial analyst tools. Use analyze_stock for summaries and trends; use "
        "fetch_market_data only when raw prices are needed. Report only numbers the "
        "tools return - never invent prices or metrics."
    ),
)


def _load(ticker: str, start_date: str, end_date: str, interval: str):
    # Plain exceptions reach the client only as "Error executing tool"; re-raising
    # bad-input errors as ToolError lets the LLM read the reason and retry.
    try:
        return fetch_price_history(ticker, start_date, end_date, interval)
    except ValueError as exc:  # includes MarketDataError
        raise ToolError(str(exc)) from exc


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
    df = _load(ticker, start_date, end_date, interval)
    total = len(df)
    truncated = total > MAX_ROWS
    if truncated:
        df = df.tail(MAX_ROWS)

    return {
        "ticker": ticker.strip().upper(),
        "interval": interval,
        "first_date": df.index[0].strftime("%Y-%m-%d"),
        "last_date": df.index[-1].strftime("%Y-%m-%d"),
        "row_count": len(df),
        "total_rows_available": total,
        "truncated": truncated,
        "prices": to_records(df),
    }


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
    df = _load(ticker, start_date, end_date, interval)
    symbol = ticker.strip().upper()
    try:
        metrics = compute_metrics(df, interval)
    except ValueError as exc:  # e.g. only one trading day in the window
        raise ToolError(str(exc)) from exc
    chart_path = build_chart(df, symbol, interval, CHART_DIR)

    return {
        "ticker": symbol,
        "interval": interval,
        "first_date": df.index[0].strftime("%Y-%m-%d"),
        "last_date": df.index[-1].strftime("%Y-%m-%d"),
        "metrics": metrics,
        "chart_path": str(chart_path),
    }


if __name__ == "__main__":
    mcp.run()

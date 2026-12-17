"""Comparison layer: several stocks side by side, and one stock against the market.

YOUR TASK: implement every function that currently raises NotImplementedError.
Check your work with:   .venv\\Scripts\\python -m pytest tests/test_comparison.py

Each tool is split in two:
  - a PURE function that only does math on DataFrames (summarize_comparison,
    benchmark_stats). The tests check these with fake prices, no internet.
  - a FETCHING function that downloads data, then calls the pure one
    (compare_stocks, benchmark_stock).
"""

from __future__ import annotations

import math
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go

from .analysis import compute_metrics, risk_ratios
from .data import (
    PERIODS_PER_YEAR,
    MarketDataError,
    align_closes,
    clean_ticker,
    fetch_many,
)

# Given: limits and defaults.
MIN_TICKERS = 2
MAX_TICKERS = 5
DEFAULT_BENCHMARK = "SPY"   # an ETF that tracks the S&P 500

# Given: the metrics compare_stocks reports for each ticker (a subset of
# compute_metrics, to keep the response small).
SUMMARY_KEYS = ["return_pct", "volatility_annualized_pct", "max_drawdown_pct", "trend_signal"]


# =====================================================================
# TOOL 1: compare_stocks
# =====================================================================


def normalize(closes: pd.DataFrame) -> pd.DataFrame:
    """
    QUESTION
        Implement normalize(closes). It rescales every column so it starts at 100,
        which makes stocks with very different prices comparable on one chart.

    INPUT
        closes : pandas.DataFrame - output of align_closes (one column per ticker)

    OUTPUT
        pandas.DataFrame - same shape; each value = close / first close * 100

    EXAMPLE
        A: 50, 55, 60      ->   100, 110, 120
        B: 400, 380, 420   ->   100,  95, 105

    FOLLOW-UP
        - A $50 stock and a $400 stock: why can't you plot their raw prices together?
    """
    # Divide each column by its own first value: every line starts at exactly 100.
    return closes / closes.iloc[0] * 100


def summarize_comparison(frames: dict[str, pd.DataFrame], interval: str = "daily") -> dict:
    """
    QUESTION
        Implement summarize_comparison(frames, interval). Given several stocks'
        price tables, compute headline metrics for each and rank them.
        PURE: no network, no files.

    INPUT
        frames   : dict[str, DataFrame] - ticker -> price table (Date index, "Close" column)
        interval : str - "daily" | "weekly" | "monthly"

    OUTPUT  a dict with two keys:
        "results": {
            ticker: {
                "return_pct", "volatility_annualized_pct",
                "max_drawdown_pct", "trend_signal"      <- from compute_metrics (SUMMARY_KEYS)
                "sharpe_ratio"                          <- from risk_ratios
            },
            ...                                         (same order as frames)
        }
        "rankings": {
            "by_return":   tickers, highest return_pct first
            "by_sharpe":   tickers, highest sharpe_ratio first, None LAST
            "by_drawdown": tickers, SMALLEST drop first (-5 beats -20, so highest value first)
        }

    REQUIREMENTS
        - For sharpe_ratio, compute returns from that ticker's Close:
            df["Close"].pct_change().dropna()
        - Ties keep the order of frames (Python's sorted() is stable).

    EXAMPLE
        frames = {"UP": rising prices, "DOWN": falling prices}
        rankings["by_return"] -> ["UP", "DOWN"]

    HINT
        sorted(tickers, key=..., reverse=True). For "None last", sort on a key that
        puts None below every number, e.g. a tuple (value is not None, value or 0).

    FOLLOW-UP
        - Why rank by Sharpe as well as by return?
        - Why is this function kept separate from the one that fetches data?
    """
    results = {}
    for symbol, df in frames.items():
        metrics = compute_metrics(df, interval)
        returns = df["Close"].astype(float).pct_change().dropna()
        sharpe = risk_ratios(returns, interval)["sharpe_ratio"]
        # Keep only the headline numbers, so the response stays small.
        results[symbol] = {key: metrics[key] for key in SUMMARY_KEYS}
        results[symbol]["sharpe_ratio"] = sharpe

    def ranked(key: str) -> list[str]:
        # Highest first. The tuple puts None below every number, so a missing
        # Sharpe ratio sorts last. sorted() is stable, so ties keep frames' order.
        return sorted(
            results,
            key=lambda s: (results[s][key] is not None, results[s][key] or 0),
            reverse=True,
        )

    return {
        "results": results,
        "rankings": {
            "by_return": ranked("return_pct"),
            "by_sharpe": ranked("sharpe_ratio"),
            # Drawdowns are negative, so "highest first" means the smallest drop.
            "by_drawdown": ranked("max_drawdown_pct"),
        },
    }


def build_comparison_chart(normalized: pd.DataFrame, interval: str, out_dir: Path) -> Path:
    """
    QUESTION
        Implement build_comparison_chart(normalized, interval, out_dir). It saves
        one interactive chart with a line per stock, all starting at 100.

    INPUT
        normalized : pandas.DataFrame - output of normalize()
        interval   : str - used in the title and file name
        out_dir    : pathlib.Path - folder to save into (create it if missing)

    OUTPUT
        pathlib.Path of the saved HTML file, named:
            "compare_<T1-T2-...>_<first-date>_<last-date>_<interval>.html"
            e.g.  compare_AAPL-MSFT_2025-01-02_2025-06-30_daily.html

    REQUIREMENTS
        - One go.Scatter line per column, named after the ticker.
        - y-axis titled "Growth of 100"; hovermode "x unified".
        - write_html(path, include_plotlyjs="cdn"), as in build_chart.
    """
    fig = go.Figure()
    for symbol in normalized.columns:
        fig.add_trace(go.Scatter(x=normalized.index, y=normalized[symbol], name=symbol))

    fig.update_layout(
        title=f"{', '.join(normalized.columns)} — {interval} growth of 100",
        yaxis_title="Growth of 100",
        hovermode="x unified",
        template="plotly_white",
        legend=dict(orientation="h", y=1.08),
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    first = normalized.index[0].strftime("%Y-%m-%d")
    last = normalized.index[-1].strftime("%Y-%m-%d")
    path = out_dir / f"compare_{'-'.join(normalized.columns)}_{first}_{last}_{interval}.html"
    fig.write_html(path, include_plotlyjs="cdn")
    return path


def compare_stocks(
    tickers: list[str],
    start_date: str,
    end_date: str,
    interval: str = "daily",
    out_dir: Path = Path("charts"),
) -> dict:
    """
    QUESTION
        Implement compare_stocks(tickers, start_date, end_date, interval, out_dir).
        It fetches 2-5 stocks, compares them, and saves a chart.

    INPUT
        tickers  : list[str] - 2 to 5 symbols, e.g. ["AAPL", "msft", "NVDA"]
        start_date, end_date, interval : as elsewhere
        out_dir  : pathlib.Path - where the chart goes (server.py passes CHART_DIR)

    OUTPUT  a dict:
        {
          "tickers":           [the tickers that were fetched, in order],
          "interval":          str,
          "common_first_date": "YYYY-MM-DD"  first date ALL tickers have,
          "common_last_date":  "YYYY-MM-DD"  last date ALL tickers have,
          "results":           from summarize_comparison,
          "rankings":          from summarize_comparison,
          "errors":            {ticker: message} for tickers that failed ({} if none),
          "chart_path":        str (not a Path - it must be JSON)
        }

    REQUIREMENTS - raise ValueError, with a helpful message, when:
        1. after strip()+upper() and removing duplicates and empties, there are
           fewer than MIN_TICKERS or more than MAX_TICKERS tickers.
           Check this BEFORE any network call.
        2. fewer than MIN_TICKERS tickers were fetched successfully. Include the
           errors in the message so the AI knows which symbols were bad.
        3. the stocks have no dates in common.
        One bad ticker among several is NOT an error: report it in "errors".

    STEPS
        validate count -> fetch_many -> check enough succeeded -> summarize_comparison
        -> align_closes -> normalize -> build_comparison_chart -> build the dict

    EXAMPLE
        compare_stocks(["AAPL", "MSFT", "TYPO"], "2025-01-01", "2025-06-30")
        -> results/rankings for AAPL and MSFT, errors {"TYPO": "No price data ..."}

    FOLLOW-UP
        - Why is a bad ticker reported instead of failing the whole request?
        - When WOULD you rather fail the whole request? (See analyze_portfolio
          in TOOLS_BLUEPRINT.txt.)
    """
    # Count distinct, non-blank tickers BEFORE any network call: a bad count is
    # the caller's mistake, and checking it costs nothing.
    unique = list(dict.fromkeys(t.strip().upper() for t in tickers if t and t.strip()))
    if not MIN_TICKERS <= len(unique) <= MAX_TICKERS:
        raise ValueError(
            f"compare_stocks needs {MIN_TICKERS}-{MAX_TICKERS} different tickers, "
            f"got {len(unique)}: {unique}"
        )

    frames, errors = fetch_many(unique, start_date, end_date, interval)
    # A bad ticker or two is fine, as long as there are still 2 stocks to compare.
    if len(frames) < MIN_TICKERS:
        raise ValueError(f"Could not fetch enough tickers to compare. Errors: {errors}")

    summary = summarize_comparison(frames, interval)

    closes = align_closes(frames)
    if closes.empty:
        raise ValueError(f"{list(frames)} have no trading dates in common")
    chart_path = build_comparison_chart(normalize(closes), interval, out_dir)

    return {
        "tickers": list(frames),
        "interval": interval,
        "common_first_date": closes.index[0].strftime("%Y-%m-%d"),
        "common_last_date": closes.index[-1].strftime("%Y-%m-%d"),
        "results": summary["results"],
        "rankings": summary["rankings"],
        "errors": errors,
        "chart_path": str(chart_path),
    }


# =====================================================================
# TOOL 2: benchmark_stock
# =====================================================================


def benchmark_stats(
    closes: pd.DataFrame, ticker: str, benchmark: str, interval: str = "daily"
) -> dict:
    """
    QUESTION
        Implement benchmark_stats(closes, ticker, benchmark, interval). It measures
        a stock against a benchmark (usually the market). PURE: no network.

    INPUT
        closes    : pandas.DataFrame - output of align_closes, with exactly the
                                       columns `ticker` and `benchmark`
        ticker    : str - the stock's column name
        benchmark : str - the benchmark's column name
        interval  : str - "daily" | "weekly" | "monthly"

    SETUP
        returns = closes.pct_change().dropna()
        rs = returns[ticker]          (stock returns)
        rm = returns[benchmark]       (market returns)
        P  = PERIODS_PER_YEAR[interval]

    OUTPUT  a dict with exactly these keys:
        first_date, last_date    : "YYYY-MM-DD" of closes' first and last rows
        data_points              : int, number of rows in closes
        stock_return_pct         : (last / first - 1) * 100 of closes[ticker]     (2 dp)
        benchmark_return_pct     : same for closes[benchmark]                     (2 dp)
        excess_return_pct        : stock_return_pct - benchmark_return_pct        (2 dp)
        beat_benchmark           : bool, excess_return_pct > 0
        beta                     : cov(rs, rm) / var(rm)                          (3 dp)
        correlation              : correlation of rs and rm                       (3 dp)
        r_squared                : correlation ** 2                               (3 dp)
        alpha_annualized_pct     : (mean(rs) - beta * mean(rm)) * P * 100         (2 dp)
        tracking_error_pct       : std(rs - rm, ddof=1) * sqrt(P) * 100           (2 dp)
        beta_label               : "more volatile than the market"  if beta > 1.2
                                   "less volatile than the market"  if beta < 0.8
                                   "moves roughly with the market"  otherwise

    REQUIREMENTS
        - fewer than 3 returns                -> ValueError
        - interval not in PERIODS_PER_YEAR    -> ValueError
        - var(rm) == 0 (benchmark never moved) -> beta, alpha, correlation,
          r_squared and beta_label are None
        - every number is a plain Python float/int/bool (JSON-safe)

    EXAMPLES  (build fake prices from returns with (1 + r).cumprod())
        stock returns == market returns      -> beta 1.0,  correlation 1.0,  alpha 0.0
        stock returns == 2 * market returns  -> beta 2.0,  correlation 1.0
        stock returns == -1 * market returns -> beta -1.0, correlation -1.0

    FOLLOW-UP
        - What does a beta of 1.5 mean in plain words?
        - Correlation vs beta: two stocks can have correlation 1 but different
          betas. How?
        - What does a positive alpha suggest? Why be careful reading it from one
          short window?
    """
    if interval not in PERIODS_PER_YEAR:
        raise ValueError(f"interval must be one of {sorted(PERIODS_PER_YEAR)}, got {interval!r}")

    returns = closes.pct_change().dropna()
    if len(returns) < 3:
        raise ValueError(
            f"Need at least 3 returns to compare {ticker} with {benchmark}, got {len(returns)}. "
            "Use a longer date range or a shorter interval."
        )

    rs, rm = returns[ticker], returns[benchmark]
    periods = PERIODS_PER_YEAR[interval]

    def total_return(col: str) -> float:
        return round(float((closes[col].iloc[-1] / closes[col].iloc[0] - 1) * 100), 2)

    stock_return = total_return(ticker)
    benchmark_return = total_return(benchmark)
    excess = round(stock_return - benchmark_return, 2)

    # If the benchmark never moved, beta (cov / var) and correlation are undefined.
    beta = alpha = correlation = r_squared = beta_label = None
    market_var = rm.var()
    if market_var > 0:
        raw_beta = rs.cov(rm) / market_var
        raw_corr = rs.corr(rm)
        beta = round(float(raw_beta), 3)
        correlation = round(float(raw_corr), 3)
        r_squared = round(float(raw_corr) ** 2, 3)
        # Jensen's alpha with a 0 risk-free rate: the return beta doesn't explain.
        alpha = round(float((rs.mean() - raw_beta * rm.mean()) * periods * 100), 2)
        if raw_beta > 1.2:
            beta_label = "more volatile than the market"
        elif raw_beta < 0.8:
            beta_label = "less volatile than the market"
        else:
            beta_label = "moves roughly with the market"

    # How far the stock's path strays from the benchmark's, per year.
    tracking_error = round(float((rs - rm).std(ddof=1) * math.sqrt(periods) * 100), 2)

    return {
        "first_date": closes.index[0].strftime("%Y-%m-%d"),
        "last_date": closes.index[-1].strftime("%Y-%m-%d"),
        "data_points": int(len(closes)),
        "stock_return_pct": stock_return,
        "benchmark_return_pct": benchmark_return,
        "excess_return_pct": excess,
        # bool() turns numpy's bool into a plain Python one, so it converts to JSON.
        "beat_benchmark": bool(excess > 0),
        "beta": beta,
        "correlation": correlation,
        "r_squared": r_squared,
        "alpha_annualized_pct": alpha,
        "tracking_error_pct": tracking_error,
        "beta_label": beta_label,
    }


def benchmark_stock(
    ticker: str,
    start_date: str,
    end_date: str,
    interval: str = "daily",
    benchmark: str = DEFAULT_BENCHMARK,
) -> dict:
    """
    QUESTION
        Implement benchmark_stock(ticker, start_date, end_date, interval, benchmark).
        It fetches a stock and a benchmark and compares them.

    INPUT
        ticker    : str - e.g. "TSLA"
        start_date, end_date, interval : as elsewhere
        benchmark : str - default DEFAULT_BENCHMARK ("SPY")

    OUTPUT
        {"ticker": cleaned ticker, "benchmark": cleaned benchmark,
         "interval": interval, **benchmark_stats(...)}

    REQUIREMENTS
        1. Clean both with clean_ticker.
        2. If they're the same after cleaning ("spy" vs "SPY"), raise ValueError
           BEFORE any network call.
        3. fetch_many([ticker, benchmark], ...). If EITHER is missing from the
           results, raise MarketDataError with its error message. (Unlike
           compare_stocks, a benchmark comparison is meaningless with one side
           missing.)
        4. closes = align_closes(frames), then return the dict above.

    FOLLOW-UP
        - Why is SPY a reasonable stand-in for "the market"? When would you use a
          different benchmark (e.g. QQQ for tech)?
    """
    symbol = clean_ticker(ticker)
    bench = clean_ticker(benchmark)
    # Comparing SPY with SPY is meaningless; catch it before any network call.
    if symbol == bench:
        raise ValueError(f"ticker and benchmark must be different, both are {symbol}")

    frames, errors = fetch_many([symbol, bench], start_date, end_date, interval)
    # Unlike compare_stocks, both sides are required.
    for needed in (symbol, bench):
        if needed not in frames:
            raise MarketDataError(errors.get(needed, f"Could not fetch {needed}"))

    closes = align_closes(frames)
    return {
        "ticker": symbol,
        "benchmark": bench,
        "interval": interval,
        **benchmark_stats(closes, symbol, bench, interval),
    }

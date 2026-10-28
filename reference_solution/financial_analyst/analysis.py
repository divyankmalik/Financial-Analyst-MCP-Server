"""Analysis layer: turn a price DataFrame into metrics and an interactive chart."""

from __future__ import annotations

import math
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from .data import PERIODS_PER_YEAR

SHORT_WINDOW = 7
LONG_WINDOW = 30


def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """
    PROBLEM
        Write add_indicators(df) that returns a COPY of a price DataFrame with
        technical-indicator columns added. Do not mutate the caller's DataFrame.

    PARAMETERS
        df : pandas.DataFrame with at least a "Close" column, ascending by date.

    RETURNS
        pandas.DataFrame - same rows plus:
            MA7       : 7-period simple moving average of Close
            MA30      : 30-period simple moving average of Close
            Return    : period-over-period % change of Close (fraction, e.g. 0.012)
            BandUpper : MA30 + 2 * (30-period rolling std of Close)
            BandLower : MA30 - 2 * (30-period rolling std of Close)
        The first (window - 1) rows of each rolling column are NaN - that is correct,
        there isn't enough history yet. Do not back-fill them.

    NOTE
        "7-day" means 7 *periods*: on weekly data MA7 is a 7-week average.
    """
    out = df.copy()
    close = out["Close"].astype(float)
    out["MA7"] = close.rolling(SHORT_WINDOW).mean()
    out["MA30"] = close.rolling(LONG_WINDOW).mean()
    out["Return"] = close.pct_change()
    std30 = close.rolling(LONG_WINDOW).std()
    out["BandUpper"] = out["MA30"] + 2 * std30
    out["BandLower"] = out["MA30"] - 2 * std30
    return out


def _last_valid(series: pd.Series) -> float | None:
    valid = series.dropna()
    return round(float(valid.iloc[-1]), 4) if not valid.empty else None


def compute_metrics(df: pd.DataFrame, interval: str = "daily") -> dict:
    """
    PROBLEM
        Write compute_metrics(df, interval) that summarizes a stock's price history
        into a flat dictionary of key metrics an analyst (or an LLM) can reason about.

    PARAMETERS
        df       : pandas.DataFrame - Date index + "Close" column (OHLCV from the fetcher).
        interval : str - "daily" | "weekly" | "monthly"; needed to annualize volatility.

    RETURNS  dict with:
        start_price, end_price      : first / last Close in the window
        return_pct                  : (end / start - 1) * 100
        high, high_date, low, low_date : max / min Close and when it happened
        ma7, ma30                   : latest 7- and 30-period moving averages (None if
                                      fewer than 7 / 30 data points)
        volatility_annualized_pct   : std(period returns) * sqrt(periods_per_year) * 100
                                      (252 daily, 52 weekly, 12 monthly)
        max_drawdown_pct            : worst peak-to-trough fall, e.g. -18.3
        best_period / worst_period  : {"date", "return_pct"} of the largest gain / loss
        trend_signal                : "bullish"  if price > MA30 and MA7 > MA30
                                      "bearish"  if price < MA30 and MA7 < MA30
                                      "mixed"    otherwise
                                      "insufficient data" if MA30 is unavailable
        data_points                 : number of rows used

    RAISES
        ValueError if df is missing "Close", has fewer than 2 rows, or interval is unknown.

    EXAMPLE
        Close = [100, 110, 99]  ->  return_pct = -1.0, max_drawdown_pct = -10.0

    FOLLOW-UP QUESTIONS AN INTERVIEWER MIGHT ASK
        - Why annualize volatility?  (So daily/weekly/monthly results are comparable.)
        - How is max drawdown computed in O(n)?  (Running max via cummax, then min of
          close / running_max - 1.)
        - Why sample std (ddof=1)?  (We're estimating volatility from a sample of returns.)
    """
    if "Close" not in df.columns:
        raise ValueError("DataFrame must contain a 'Close' column")
    if len(df) < 2:
        raise ValueError("Need at least 2 data points to compute metrics")
    if interval not in PERIODS_PER_YEAR:
        raise ValueError(f"interval must be one of {sorted(PERIODS_PER_YEAR)}, got {interval!r}")

    ind = add_indicators(df)
    close = ind["Close"].astype(float)
    returns = ind["Return"].dropna()

    start_price, end_price = float(close.iloc[0]), float(close.iloc[-1])
    volatility = (
        returns.std(ddof=1) * math.sqrt(PERIODS_PER_YEAR[interval]) * 100
        if len(returns) > 1
        else 0.0
    )
    drawdown = close / close.cummax() - 1

    ma7, ma30 = _last_valid(ind["MA7"]), _last_valid(ind["MA30"])
    if ma7 is None or ma30 is None:
        trend = "insufficient data"
    elif end_price > ma30 and ma7 > ma30:
        trend = "bullish"
    elif end_price < ma30 and ma7 < ma30:
        trend = "bearish"
    else:
        trend = "mixed"

    def _date(ts) -> str:
        return pd.Timestamp(ts).strftime("%Y-%m-%d")

    return {
        "start_price": round(start_price, 4),
        "end_price": round(end_price, 4),
        "return_pct": round((end_price / start_price - 1) * 100, 2),
        "high": round(float(close.max()), 4),
        "high_date": _date(close.idxmax()),
        "low": round(float(close.min()), 4),
        "low_date": _date(close.idxmin()),
        "ma7": ma7,
        "ma30": ma30,
        "volatility_annualized_pct": round(float(volatility), 2),
        "max_drawdown_pct": round(float(drawdown.min()) * 100, 2),
        "best_period": {
            "date": _date(returns.idxmax()),
            "return_pct": round(float(returns.max()) * 100, 2),
        },
        "worst_period": {
            "date": _date(returns.idxmin()),
            "return_pct": round(float(returns.min()) * 100, 2),
        },
        "trend_signal": trend,
        "data_points": int(len(close)),
    }


def build_chart(df: pd.DataFrame, ticker: str, interval: str, out_dir: Path) -> Path:
    """
    PROBLEM
        Write build_chart(df, ticker, interval, out_dir) that saves an interactive
        price chart to disk and returns its path.

    PARAMETERS
        df       : pandas.DataFrame - Date index + OHLCV columns.
        ticker   : str - used in the title and the file name.
        interval : str - used in the file name so different intervals don't overwrite.
        out_dir  : pathlib.Path - folder to write into (created if missing).

    RETURNS
        pathlib.Path to an HTML file named "<TICKER>_<first-date>_<last-date>_<interval>.html"
        containing two stacked panels that share the x-axis:
            top    : Close line, MA7, MA30, and a shaded +/-2 sigma volatility band around MA30
            bottom : Volume bars

    WHY HTML?
        Plotly HTML needs no extra binary (PNG export needs `kaleido`), stays
        interactive (hover, zoom), and opens in any browser.
    """
    ind = add_indicators(df)
    x = ind.index

    fig = make_subplots(
        rows=2, cols=1, shared_xaxes=True, row_heights=[0.75, 0.25], vertical_spacing=0.04
    )
    fig.add_trace(
        go.Scatter(x=x, y=ind["BandUpper"], line=dict(width=0), showlegend=False, hoverinfo="skip"),
        row=1, col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=x, y=ind["BandLower"], line=dict(width=0), fill="tonexty",
            fillcolor="rgba(120,120,120,0.15)", name="±2σ band (30)", hoverinfo="skip",
        ),
        row=1, col=1,
    )
    fig.add_trace(go.Scatter(x=x, y=ind["Close"], name="Close", line=dict(width=2)), row=1, col=1)
    fig.add_trace(go.Scatter(x=x, y=ind["MA7"], name="MA7", line=dict(dash="dot")), row=1, col=1)
    fig.add_trace(go.Scatter(x=x, y=ind["MA30"], name="MA30", line=dict(dash="dash")), row=1, col=1)
    fig.add_trace(go.Bar(x=x, y=ind["Volume"], name="Volume", opacity=0.5), row=2, col=1)

    fig.update_layout(
        title=f"{ticker} — {interval} close with moving averages",
        hovermode="x unified",
        template="plotly_white",
        legend=dict(orientation="h", y=1.08),
    )
    fig.update_yaxes(title_text="Price", row=1, col=1)
    fig.update_yaxes(title_text="Volume", row=2, col=1)

    out_dir.mkdir(parents=True, exist_ok=True)
    first, last = x[0].strftime("%Y-%m-%d"), x[-1].strftime("%Y-%m-%d")
    path = out_dir / f"{ticker}_{first}_{last}_{interval}.html"
    fig.write_html(path, include_plotlyjs="cdn")
    return path

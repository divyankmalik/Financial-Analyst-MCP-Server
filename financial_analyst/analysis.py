"""Analysis layer: turn a price DataFrame into metrics and an interactive chart.

YOUR TASK: implement every function that currently raises NotImplementedError.
Check your work with:   .venv\\Scripts\\python -m pytest
"""

from __future__ import annotations

import math
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from .data import PERIODS_PER_YEAR

# Given: moving-average window sizes, in periods.
SHORT_WINDOW = 7
LONG_WINDOW = 30

# Given: annual risk-free rate used by the Sharpe and Sortino ratios (0.04 = 4%).
# Kept at 0 for simplicity.
RISK_FREE_RATE = 0.0


def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """
    QUESTION
        Implement add_indicators(df). It returns a NEW DataFrame with
        technical-indicator columns added to the price data.

    INPUT
        df : pandas.DataFrame - has at least a "Close" column, sorted oldest to newest.

    OUTPUT
        A COPY of df with these extra columns:
            MA7       : simple moving average of Close over the last SHORT_WINDOW (7) rows
            MA30      : simple moving average of Close over the last LONG_WINDOW (30) rows
            Return    : percent change in Close from the previous row, as a fraction
                        (a rise from 100 to 101.2 -> 0.012)
            BandUpper : MA30 + 2 * (standard deviation of Close over the last 30 rows)
            BandLower : MA30 - 2 * (standard deviation of Close over the last 30 rows)

    REQUIREMENTS
        - Do NOT modify the caller's DataFrame.
        - For a row that doesn't have enough history yet, the value must be NaN.
          Do not fill or back-fill it. With 40 rows:
            MA7 has 6 NaNs at the start, MA30 has 29, and Return has 1.
        - Use vectorized pandas operations. No Python for-loops over rows.

    EXAMPLE
        Close = [1, 2, 3, ..., 40]
        out["MA7"].iloc[-1]  -> mean(34..40) = 37.0
        out["MA7"].iloc[5]   -> NaN

    FOLLOW-UP
        - What is the time complexity of a rolling mean, done naively and done well?
        - On WEEKLY data, what does "MA7" actually measure?
        - What is a Bollinger band, and what does a price above the upper band suggest?
    """
    out = df.copy()
    close = out["Close"]

    out["MA7"] = close.rolling(7).mean()
    out["MA30"] = close.rolling(30).mean()

    out["Return"] = close.pct_change()

    std30 = close.rolling(30).std()

    out["BandUpper"] = out["MA30"] + 2 * std30

    out["BandLower"] = out["MA30"] - 2 * std30

    return out


def _last_valid(series: pd.Series) -> float | None:
    """
    QUESTION
        Implement _last_valid(series). It returns the most recent non-NaN value
        of a Series, rounded to 4 decimal places.

    INPUT
        series : pandas.Series of floats (may contain NaN, may be all NaN).

    OUTPUT
        float rounded to 4 decimals, or None if every value is NaN or the Series is empty.
        It must be a plain Python float, not numpy.float64.

    EXAMPLES
        [NaN, NaN, 3.14159265]   -> 3.1416
        [1.0, 2.0, NaN]          -> 2.0
        [NaN, NaN]               -> None
    """
    valid = series.dropna()

    if valid.empty:
        return None

    last = valid.iloc[-1]

    return round(float(last), 4)
    




def compute_metrics(df: pd.DataFrame, interval: str = "daily") -> dict:
    """
    QUESTION
        Implement compute_metrics(df, interval). It summarizes a stock's price
        history into a dictionary of key metrics, like a financial analyst would.

    INPUT
        df       : pandas.DataFrame - Date index + "Close" column, sorted oldest to newest.
        interval : str - "daily" | "weekly" | "monthly". Needed to annualize volatility.

    OUTPUT - a dict with EXACTLY these keys:
        start_price               : first Close in the window
        end_price                 : last Close in the window
        return_pct                : total return in percent, rounded to 2 decimals
        high, high_date           : highest Close and its date ("YYYY-MM-DD")
        low, low_date             : lowest Close and its date ("YYYY-MM-DD")
        ma7, ma30                 : the LATEST 7- and 30-period moving averages, or None
                                    if there aren't enough rows (use add_indicators
                                    and _last_valid)
        volatility_annualized_pct : standard deviation of the period returns,
                                    annualized with PERIODS_PER_YEAR[interval], in
                                    percent, rounded to 2 decimals. Use 0.0 if there
                                    are fewer than 2 returns.
        max_drawdown_pct          : the largest peak-to-trough fall, in percent,
                                    rounded to 2 decimals (0 or negative, e.g. -20.56)
        best_period               : {"date": ..., "return_pct": ...} for the biggest single-period gain
        worst_period              : {"date": ..., "return_pct": ...} for the biggest single-period loss
        trend_signal              : one of:
                                      "bullish"           if end_price > MA30 and MA7 > MA30
                                      "bearish"           if end_price < MA30 and MA7 < MA30
                                      "mixed"             otherwise
                                      "insufficient data" if MA7 or MA30 is None
        data_points               : number of rows (int)

        Round prices to 4 decimals. Every value must be JSON-serializable
        (plain Python float/int/str/None, no numpy types).

    REQUIREMENTS - raise ValueError when:
        - df has no "Close" column
        - df has fewer than 2 rows
        - interval is not a key of PERIODS_PER_YEAR

    EXAMPLES
        Close = [100, 110, 99]  (daily)
            return_pct        -> -1.0      (99 / 100 - 1)
            max_drawdown_pct  -> -10.0     (peak 110, then trough 99)
            best_period       -> {"date": <day 2>, "return_pct": 10.0}
            worst_period      -> {"date": <day 3>, "return_pct": -10.0}
            ma7, ma30         -> None, None
            trend_signal      -> "insufficient data"

        Close = [50.0] * 40
            volatility_annualized_pct -> 0.0,  max_drawdown_pct -> 0.0

        Close = 100, 101, ..., 139   -> trend_signal "bullish"
        Close = 140, 139, ..., 101   -> trend_signal "bearish"

    CONSTRAINT
        Compute max drawdown in O(n). A nested loop over every (peak, trough)
        pair, which is O(n^2), will not be accepted.

    FOLLOW-UP
        - Why annualize volatility? Why multiply by the SQUARE ROOT of 252 instead of 252?
        - Why 252 and not 365?
        - Sample standard deviation (ddof=1) or population (ddof=0)? Which, and why?
        - Is "bullish" here investment advice? What are the limits of this signal?
        - How would you add a Sharpe ratio? What extra input would you need?
    """
    if "Close" not in df:
        raise ValueError
    if len(df) < 2:
        raise ValueError
    if interval not in PERIODS_PER_YEAR:
        raise ValueError

    ind     = add_indicators(df)
    close   = ind["Close"].astype(float)
    returns = ind["Return"].dropna() 
    start_price = close.iloc[0]
    end_price = close.iloc[-1]

    return_pct = (end_price / start_price - 1) * 100
    high,high_date = close.max()  , close.idxmax()  
    low , low_date = close.min()  , close.idxmin() 
    ma7  = _last_valid(ind["MA7"])
    ma30 = _last_valid(ind["MA30"])

    # Annualized volatility in percent. The std of a single return is NaN,
    # so with fewer than 2 returns, report 0.0 instead.
    volatility = (
        returns.std(ddof=1) * math.sqrt(PERIODS_PER_YEAR[interval]) * 100
        if len(returns) > 1
        else 0.0
    )

    

    running_peak = close.cummax()
    drawdown     = close / running_peak - 1
    max_drawdown = drawdown.min() * 100

    best_period = {
    "date": returns.idxmax().strftime("%Y-%m-%d"),
    "return_pct": round(float(returns.max()) * 100, 2),
    }

    worst_period = {
    "date": returns.idxmin().strftime("%Y-%m-%d"),
    "return_pct": round(float(returns.min()) * 100, 2),
    }

    # Store the signal instead of returning it: it's one entry in the dict below.
    # `is None` (not `not ma7`) so an average of exactly 0.0 isn't treated as missing.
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

    # float()/int() turn numpy numbers into plain Python ones, so this converts to JSON.
    return {
        "start_price": round(float(start_price), 4),
        "end_price": round(float(end_price), 4),
        "return_pct": round(float(return_pct), 2),
        "high": round(float(high), 4),
        "high_date": _date(high_date),
        "low": round(float(low), 4),
        "low_date": _date(low_date),
        "ma7": ma7,
        "ma30": ma30,
        "volatility_annualized_pct": round(float(volatility), 2),
        "max_drawdown_pct": round(float(max_drawdown), 2),
        "best_period": best_period,
        "worst_period": worst_period,
        "trend_signal": trend,
        "data_points": int(len(close)),
    }
    








def build_chart(df: pd.DataFrame, ticker: str, interval: str, out_dir: Path) -> Path:
    """
    QUESTION
        Implement build_chart(df, ticker, interval, out_dir). It saves an
        interactive Plotly price chart as an HTML file and returns the file's path.

    INPUT
        df       : pandas.DataFrame - Date index + Open/High/Low/Close/Volume.
        ticker   : str - used in the chart title and the file name.
        interval : str - used in the title and the file name.
        out_dir  : pathlib.Path - folder to save into. It might not exist yet.

    OUTPUT
        pathlib.Path of the saved file, named:
            "<TICKER>_<first-date>_<last-date>_<interval>.html"
            e.g.  charts/MSFT_2025-01-02_2025-06-30_daily.html

    REQUIREMENTS
        Two panels stacked vertically that share the same x-axis (dates):
          TOP panel (about 75% of the height):
            - Close price line
            - MA7 line and MA30 line, styled differently (e.g. dotted / dashed)
            - A shaded volatility band between BandLower and BandUpper
          BOTTOM panel (about 25% of the height):
            - Volume as bars
        Also:
            - Title includes the ticker and the interval.
            - Hovering shows every series' value for that date.
            - Create out_dir if it doesn't exist.
            - Running it twice with the same inputs overwrites the same file
              (no duplicate files).

    HINTS (Plotly APIs you'll need)
        make_subplots(rows=..., cols=..., shared_xaxes=..., row_heights=...)
        go.Scatter(..., fill="tonexty")   - fills the area down to the previous trace
        go.Bar(...)
        fig.write_html(path, include_plotlyjs="cdn")

    FOLLOW-UP
        - Why save HTML instead of a PNG?
        - Why does the file name include the dates and the interval?
        - The server can be started from any working directory. How does that
          affect where you save the file?
    """
    # Add MA7, MA30 and the band columns, and use the dates as the x-axis.
    ind = add_indicators(df)
    x   = ind.index
    # Two stacked panels sharing one date axis: price on top (75%), volume below (25%).
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.75, 0.25])

    # TOP panel (row 1)
    # a. Upper band: an invisible line (width 0) that the fill below reaches up to.
    fig.add_trace(
        go.Scatter(x=x, y=ind["BandUpper"], line=dict(width=0), showlegend=False, hoverinfo="skip"),
        row=1, col=1,
    )
    # b. Lower band: "tonexty" shades from this line up to the previous trace (the upper band).
    fig.add_trace(
        go.Scatter(
            x=x, y=ind["BandLower"], line=dict(width=0), fill="tonexty",
            fillcolor="rgba(120,120,120,0.15)", name="±2σ band (30)", hoverinfo="skip",
        ),
        row=1, col=1,
    )
    # c-e. Price and moving averages, drawn on top of the band.
    fig.add_trace(go.Scatter(x=x, y=ind["Close"], name="Close", line=dict(width=2)), row=1, col=1)
    fig.add_trace(go.Scatter(x=x, y=ind["MA7"], name="MA7", line=dict(dash="dot")), row=1, col=1)
    fig.add_trace(go.Scatter(x=x, y=ind["MA30"], name="MA30", line=dict(dash="dash")), row=1, col=1)

    # BOTTOM panel (row 2): volume bars.
    fig.add_trace(go.Bar(x=x, y=ind["Volume"], name="Volume", opacity=0.5), row=2, col=1)

    # Title and layout. "x unified" shows every series' value for the hovered date.
    fig.update_layout(
        title=f"{ticker} — {interval} close with moving averages",
        hovermode="x unified",
        template="plotly_white",
        legend=dict(orientation="h", y=1.08),
    )
    fig.update_yaxes(title_text="Price", row=1, col=1)
    fig.update_yaxes(title_text="Volume", row=2, col=1)

    # Create the folder if needed; exist_ok=True means no error if it already exists.
    out_dir.mkdir(parents=True, exist_ok=True)
    # The name includes the dates and interval, so different requests don't overwrite
    # each other, while the same request overwrites its own file.
    first, last = x[0].strftime("%Y-%m-%d"), x[-1].strftime("%Y-%m-%d")
    path = out_dir / f"{ticker}_{first}_{last}_{interval}.html"
    # "cdn" loads Plotly from the internet instead of embedding it, keeping the file small.
    fig.write_html(path, include_plotlyjs="cdn")
    return path


def risk_ratios(
    returns: pd.Series, interval: str = "daily", rf: float = RISK_FREE_RATE
) -> dict:
    """
    QUESTION
        Implement risk_ratios(returns, interval, rf). It measures whether a
        stock's return was worth the risk taken to get it.

    INPUT
        returns  : pandas.Series - period returns as fractions (0.01 = +1%),
                                   NaN already removed
        interval : str   - "daily" | "weekly" | "monthly"
        rf       : float - annual risk-free rate as a fraction (default RISK_FREE_RATE)

    OUTPUT
        {"sharpe_ratio": float | None, "sortino_ratio": float | None}
        Each rounded to 2 decimals, as a plain Python float.

    FORMULAS  (P = PERIODS_PER_YEAR[interval])
        annual_return = mean(returns) * P
        annual_vol    = std(returns, ddof=1) * sqrt(P)
        sharpe        = (annual_return - rf) / annual_vol

        downside      = only the negative returns
        downside_vol  = std(downside, ddof=1) * sqrt(P)
        sortino       = (annual_return - rf) / downside_vol

    REQUIREMENTS
        - interval not in PERIODS_PER_YEAR      -> ValueError
        - fewer than 2 returns                  -> both None
        - annual_vol == 0 (prices never moved)  -> sharpe None  (no division by zero)
        - fewer than 2 negative returns, or
          downside_vol == 0                     -> sortino None

    EXAMPLES
        risk_ratios(pd.Series([0.01]))              -> {"sharpe_ratio": None, "sortino_ratio": None}
        risk_ratios(pd.Series([0.01, 0.01, 0.01]))  -> {"sharpe_ratio": None, "sortino_ratio": None}

    FOLLOW-UP
        - What does a Sharpe ratio of 1.5 mean? Roughly what counts as good?
        - Why does Sortino only use the negative returns?
        - Why subtract the risk-free rate at all?
        - OPTIONAL: add both ratios to compute_metrics' output, so analyze_stock
          reports them too.
    """
    if interval not in PERIODS_PER_YEAR:
        raise ValueError(f"interval must be one of {sorted(PERIODS_PER_YEAR)}, got {interval!r}")

    ratios = {"sharpe_ratio": None, "sortino_ratio": None}
    # A standard deviation needs at least 2 values.
    if len(returns) < 2:
        return ratios

    periods = PERIODS_PER_YEAR[interval]
    annual_return = returns.mean() * periods
    annual_vol = returns.std(ddof=1) * math.sqrt(periods)

    # Prices that never moved have no volatility: the ratio is undefined, not infinite.
    if annual_vol > 0:
        ratios["sharpe_ratio"] = round(float((annual_return - rf) / annual_vol), 2)

    # Sortino only counts the bad days as risk.
    downside = returns[returns < 0]
    if len(downside) >= 2:
        downside_vol = downside.std(ddof=1) * math.sqrt(periods)
        if downside_vol > 0:
            ratios["sortino_ratio"] = round(float((annual_return - rf) / downside_vol), 2)

    return ratios

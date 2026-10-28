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
    raise NotImplementedError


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
    raise NotImplementedError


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
    raise NotImplementedError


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
    raise NotImplementedError

# MCP-Powered Financial Analyst

A local MCP server that gives Claude Desktop / Cursor two tools:

| Tool | What it does |
|---|---|
| `fetch_market_data(ticker, start_date, end_date, interval)` | Gets real OHLCV prices from Yahoo Finance (daily/weekly/monthly) |
| `analyze_stock(ticker, start_date, end_date, interval)` | Computes 7/30-period moving averages, return %, annualized volatility, max drawdown and a trend signal, and saves an interactive Plotly chart |

See [ARCHITECTURE.txt](ARCHITECTURE.txt) for the full design walkthrough.

## Setup

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m pytest
```

## Connect to Claude Desktop

Copy the contents of [claude_desktop_config.example.json](claude_desktop_config.example.json) into
`%APPDATA%\Claude\claude_desktop_config.json`, adjust the paths if you moved the repo, and restart Claude Desktop.

Then ask something like: *"Analyze NVDA weekly for 2025 and tell me how volatile it was."*

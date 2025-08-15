# Modern Portfolio Theory Application

A production-ready, CLI-first Python application for exploring **Modern Portfolio Theory (MPT)**:
- Pulls historical prices
- Computes mean–variance statistics
- Traces the efficient frontier
- Finds the **global minimum variance** and **maximum Sharpe** portfolios
- Optional backtests and Matplotlib plots
- CI via GitHub Actions + linting & tests

## Quickstart

```bash
# 1) Create and activate a virtual environment (recommended)
python -m venv .venv && . .venv/bin/activate  # On Windows: .venv\Scripts\activate

# 2) Install
pip install -r requirements.txt

# 3) Optimize a portfolio
python -m mpt_app.cli optimize --tickers AAPL MSFT GOOG --start 2020-01-01 --end 2025-01-01

# 4) Plot an efficient frontier
python -m mpt_app.cli plot --tickers AAPL MSFT GOOG --start 2020-01-01 --end 2025-01-01
```

## Features
- Data loader (yfinance) with caching
- Annualized mean/volatility, covariance matrix
- Efficient frontier via SciPy `minimize`
- Constraints: long-only, weights sum to 1
- Risk-free rate configurable
- Backtesting with monthly rebalancing
- Clean plots (Matplotlib)

## Project Layout
```
mpt_app/
├── src/mpt_app/
│   ├── __init__.py
│   ├── config.py
│   ├── data.py
│   ├── optimizer.py
│   ├── backtest.py
│   ├── plot.py
│   └── cli.py
├── tests/
│   └── test_optimizer.py
├── examples/
│   └── example_config.yaml
├── notebooks/
│   └── getting_started.ipynb
├── .github/workflows/ci.yml
├── .gitignore
├── LICENSE
├── requirements.txt
└── README.md
```

## License
MIT

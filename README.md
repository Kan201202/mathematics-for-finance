# Mathematics for Finance: Pairs Trading on Sector ETFs

A statistical-arbitrage (pairs trading) study on US sector SPDR ETFs
(XLF, XLK, XLV, XLE, XLI, XLP, XLU, XLY), 2018–2024.

## Modules
- `data.py`: downloads and caches adjusted close prices (yfinance), log returns, spreads
- `pairs.py`: correlation screen, Engle–Granger cointegration, ADF test, hedge ratio, half-life
- `signals.py`: rolling z-score of the spread and entry/exit/stop signals
- `backtest.py`: pair returns with transaction costs and performance statistics
- `risk.py`: stop-loss overlay
- `demo.ipynb`: end-to-end walkthrough

## Setup
```bash
pip install pandas numpy statsmodels yfinance matplotlib
```
Open `demo.ipynb`. Cached prices are in `data/prices.csv`.

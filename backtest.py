import pandas as pd
import numpy as np

def compute_pair_returns(prices: pd.DataFrame, t1: str, t2: str, hedge_ratio: float, signal: pd.Series, cost_bps=5) -> pd.Series:

    r1 = prices[t1].pct_change()
    r2 = prices[t2].pct_change()

    gross = signal.shift(1) * (r1 - hedge_ratio * r2)

    trades = signal.diff().abs()
    cost = trades * (cost_bps / 10000)

    return (gross - cost).dropna()

def performance_stats(returns: pd.Series) -> dict:

    ann = 252
    sharpe = (returns.mean() / returns.std()) * np.sqrt(ann)
    cagr = (1 + returns).prod() ** (ann / len(returns)) - 1
    cum = (1 + returns).cumprod()
    dd = (cum/cum.cummax() - 1).min()
    win_rate = (returns > 0).mean()

    return {
        "sharpe": round(sharpe, 3),
        "cagr_pct": round(cagr * 100, 2),
        "max_dd_pct": round(dd * 100, 2),
        "win_rate": round(win_rate, 3),
        "n_days": len(returns),
    }

def walk_forward_backtest(prices, t1, t2, hedge_ratio, signal, train_months = 24, test_months = 6) -> pd.DataFrame:

    results = []
    dates = prices.index
    step = pd.DateOffset(months=test_months)
    window = pd.DateOffset(months=train_months)
    start = dates[0] + window

    t = start

    while t < dates[-1]:
        test_end = t + step
        test_mask = (dates >= t) & (dates < test_end)
        test_prices = prices[test_mask]
        test_signal = signal[test_mask]
        if len(test_prices) < 20:
            break

        rets = compute_pair_returns(test_prices, t1, t2, hedge_ratio, test_signal)
        stats = performance_stats(rets)
        stats["period_start"] = str(t.date())
        results.append(stats)
        t = test_end

    return pd.DataFrame(results)
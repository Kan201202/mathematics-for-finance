import pandas as pd
import numpy as np
from statsmodels.tsa.stattools import coint,adfuller
from statsmodels.regression.linear_model import OLS
from statsmodels.tools import add_constant
import itertools

def correlation_screen(prices: pd.DataFrame, min_corr=0.7) -> list[tuple]:
    corr = prices.corr()
    tickers = list(prices.columns)
    candidates = []

    for t1,t2 in itertools.combinations(tickers, 2):
        if corr.loc[t1,t2] >= min_corr:
            candidates.append((t1,t2, round(corr.loc[t1,t2], 3)))

    return sorted(candidates, key=lambda x: -x[2])

def cointegration_test(prices: pd.DataFrame, t1: str, t2: str) -> dict:
    y,x = prices[t1], prices[t2]
    score, pvalue, _ = coint(y,x)

    model = OLS(y, add_constant(x)).fit()
    hedge_ratio = model.params[t2]

    spread = y - hedge_ratio * x
    adf_stat, adf_p, _, _, _, _ = adfuller(spread)

    spread_leg = spread.shift(1).dropna()
    delta = spread.diff().dropna()
    beta = OLS(delta, add_constant(spread_leg)).fit().params[0]
    half_life = -np.log(2) / beta if beta < 0 else np.inf

    return {
        "pair": (t1, t2),
        "coint_pvalue": round(pvalue, 4),
        "hedge_ratio": round(hedge_ratio, 4),
        "adf_pvalue": round(adf_p, 4),
        "half_life_days": round(half_life, 1),
        "is_cointegrated": pvalue < 0.05 and adf_p < 0.05
    } 

def find_best_pairs(prices: pd.DataFrame, top_n = 3) -> list[dict]:
    candidates = correlation_screen(prices)
    results = []

    for t1, t2, _ in candidates:
        result  = cointegration_test(prices, t1, t2)
        if result["is_cointegrated"] and 5 <= result["half_life_days"] <= 60:
            results.append(result)
    
    return sorted(results, key=lambda x: x["coint_pvalue"])[:top_n]
import pandas as pd
import numpy as np
pd.set_option('future.no_silent_downcasting', True)

def apply_stoploss(pnl: pd.Series, signal: pd.Series, max_loss_pct=0.05) -> pd.Series:
    # pnl and signal may have different lengths due to dropna — work on common index
    common = signal.index.intersection(pnl.index)
    pnl = pnl.loc[common]
    sig = signal.loc[common]

    adj = sig.copy()
    trade_pnl = 0.0
    in_trade = False

    for i in range(1, len(sig)):
        if sig.iloc[i] != 0 and not in_trade:
            in_trade = True
            trade_pnl = 0.0
        if in_trade:
            trade_pnl += pnl.iloc[i]
            if trade_pnl < -max_loss_pct:
                adj.iloc[i] = 0
                in_trade = False
                trade_pnl = 0.0
        if sig.iloc[i] == 0:
            in_trade = False

    # return on original signal index, filling the dropped first row with 0
    return adj.reindex(signal.index).fillna(0)

def rolling_var(returns: pd.Series, window=60, confidence=0.95) -> pd.Series:
    var = returns.rolling(window).quantile(1 - confidence)
    return var

def position_within_var_limit(signal: pd.Series, returns: pd.Series, var_limit = -0.02) -> pd.Series:

    var = rolling_var(returns)
    breach = var < var_limit
    adj = signal.copy()
    breach = breach.reindex(adj.index).fillna(False)
    adj[breach] = 0
    return adj

def apply_time_stop(signal: pd.Series, max_holding_days=20) -> pd.Series:
    adj = signal.copy()
    holding = 0
    for i in range(1, len(signal)):
        if signal.iloc[i] != 0:
            holding += 1
            if holding >= max_holding_days:
                adj.iloc[i] = 0
                holding = 0
        else:
            holding = 0
    return adj
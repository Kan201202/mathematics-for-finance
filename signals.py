import pandas as pd
import numpy as np

def compute_zscore(spread: pd.Series, window=30) -> pd.Series:

    mean = spread.rolling(window=window).mean()
    std = spread.rolling(window=window).std()
    return (spread - mean) / std

def generate_signals(zscore: pd.Series, entry_z=2.0, exit_z=0.5, stop_z=3.5) -> pd.Series:

    signal = pd.Series(0, index=zscore.index, dtype=float)
    position = 0

    for i in range(1, len(zscore)):
        z = zscore.iloc[i]
        if np.isnan(z):
            signal.iloc[i] = 0
            continue

        if position == 0:
            if z < -entry_z:
                position = 1
            elif z > entry_z:
                position = -1
        
        elif position == 1:
            if -exit_z < z or z > stop_z:
                position = 0
        elif position == -1:
            if z < exit_z or z < -stop_z:
                position = 0

        signal.iloc[i] = position

    return signal


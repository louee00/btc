import numpy as np
import pandas as pd


def atr(df, n=14):
    pc = df["close"].shift(1)
    tr = pd.concat([df["high"] - df["low"], (df["high"] - pc).abs(), (df["low"] - pc).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1.0 / n, adjust=False, min_periods=1).mean()


def zscore(s, n=48):
    m = s.rolling(n, min_periods=10).mean()
    sd = s.rolling(n, min_periods=10).std()
    z = (s - m) / sd.replace(0, np.nan)
    return z.replace([np.inf, -np.inf], np.nan).fillna(0.0)


def find_pivots(df, n=3):
    """Returns list of (kind, idx, confirmed_idx, price). A pivot at i is confirmed at i+n."""
    h = df["high"].values
    l = df["low"].values
    out = []
    for i in range(n, len(df) - n):
        if h[i] > h[i - n:i].max() and h[i] >= h[i + 1:i + n + 1].max():
            out.append(("high", i, i + n, float(h[i])))
        if l[i] < l[i - n:i].min() and l[i] <= l[i + 1:i + n + 1].min():
            out.append(("low", i, i + n, float(l[i])))
    return out


def clip(x, lo, hi):
    return max(lo, min(hi, x))

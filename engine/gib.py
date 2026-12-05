import numpy as np
import pandas as pd

import config
from engine.utils import atr


def _profile(h, l, c, v, s, e, lo, hi):
    if hi <= lo:
        return float(lo), float(lo), float(hi)
    bins = np.linspace(lo, hi, config.PROFILE_BINS + 1)
    vol = np.zeros(config.PROFILE_BINS)
    tp = (h[s:e + 1] + l[s:e + 1] + c[s:e + 1]) / 3.0
    idx = np.clip(np.searchsorted(bins, tp, side="right") - 1, 0, config.PROFILE_BINS - 1)
    for k, vv in zip(idx, v[s:e + 1]):
        vol[k] += vv
    poc = int(vol.argmax())
    total = vol.sum()
    lo_i = hi_i = poc
    acc = vol[poc]
    while acc < config.VALUE_AREA * total and (lo_i > 0 or hi_i < len(vol) - 1):
        up = vol[hi_i + 1] if hi_i < len(vol) - 1 else -1
        dn = vol[lo_i - 1] if lo_i > 0 else -1
        if up >= dn:
            hi_i += 1
            acc += vol[hi_i]
        else:
            lo_i -= 1
            acc += vol[lo_i]
    poc_px = (bins[poc] + bins[poc + 1]) / 2.0
    return float(poc_px), float(bins[lo_i]), float(bins[hi_i + 1])


def analyze(df):
    n = len(df)
    o, h, l, c, v = (df[k].values for k in ("open", "high", "low", "close", "volume"))
    a = atr(df, config.ATR_PERIOD).values
    prev_a = np.concatenate([[a[0]], a[:-1]])

    # fair value gaps
    fvgs = []
    for i in range(2, n):
        at = prev_a[i]
        up = l[i] - h[i - 2]
        dn = l[i - 2] - h[i]
        if up > config.FVG_MIN_ATR * at and c[i - 1] > o[i - 1]:
            fvgs.append({"dir": 1, "start": i - 1, "created": i, "lo": float(h[i - 2]), "hi": float(l[i]),
                         "filled": None, "touched": None})
        elif dn > config.FVG_MIN_ATR * at and c[i - 1] < o[i - 1]:
            fvgs.append({"dir": -1, "start": i - 1, "created": i, "lo": float(h[i]), "hi": float(l[i - 2]),
                         "filled": None, "touched": None})
    for g in fvgs:
        for t in range(g["created"] + 1, n):
            if g["dir"] == 1:
                if l[t] <= g["hi"] and g["touched"] is None:
                    g["touched"] = t
                if l[t] <= g["lo"]:
                    g["filled"] = t
                    break
            else:
                if h[t] >= g["lo"] and g["touched"] is None:
                    g["touched"] = t
                if h[t] >= g["hi"]:
                    g["filled"] = t
                    break

    # impulse legs and displacement
    legs = []
    sg = np.sign(c - o)
    i = 0
    while i < n:
        if sg[i] == 0:
            i += 1
            continue
        j = i
        while j + 1 < n and sg[j + 1] == sg[i]:
            j += 1
        at = a[i - 1] if i > 0 else a[i]
        d = int(sg[i])
        p0, p1 = o[i], c[j]
        net = abs(p1 - p0)
        ln = j - i + 1
        if (ln >= 2 and net >= config.IMPULSE_ATR * at) or (ln == 1 and net >= config.SINGLE_BAR_DISP_ATR * at):
            span = max(h[i:j + 1].max() - l[i:j + 1].min(), 1e-9)
            legs.append({"dir": d, "start": i, "end": j, "p0": float(p0), "p1": float(p1),
                         "disp": float(net / at), "eff": float(net / span), "bars": ln})
        i = j + 1

    # balance zones
    in_bal = np.zeros(n, dtype=bool)
    zones = []
    cur = None
    W = config.BAL_WINDOW
    for t in range(W - 1, n):
        s = t - W + 1
        hi, lo = h[s:t + 1].max(), l[s:t + 1].min()
        path = np.abs(np.diff(c[s:t + 1])).sum()
        er = abs(c[t] - c[s]) / path if path > 0 else 0.0
        if (hi - lo) <= config.BAL_RANGE_ATR * a[t] and er < config.BAL_ER_MAX:
            in_bal[t] = True
            if cur is not None and t - cur["end"] <= 1:
                cur["end"] = t
            else:
                if cur is not None:
                    zones.append(cur)
                cur = {"start": s, "end": t}
    if cur is not None:
        zones.append(cur)
    for z in zones:
        z["hi"] = float(h[z["start"]:z["end"] + 1].max())
        z["lo"] = float(l[z["start"]:z["end"] + 1].min())
        z["poc"], z["val"], z["vah"] = _profile(h, l, c, v, z["start"], z["end"], z["lo"], z["hi"])

    cols = pd.DataFrame({
        "disp": (c - o) / prev_a,
        "disp3": (c - pd.Series(c).shift(3).fillna(pd.Series(o)).values) / prev_a,
        "in_balance": in_bal,
    })
    return {"fvgs": fvgs, "legs": legs, "balance": zones, "cols": cols}


def state(g, n):
    for leg in reversed(g["legs"]):
        if leg["end"] >= n - 3:
            return "IMPULSE_UP" if leg["dir"] == 1 else "IMPULSE_DOWN"
        break
    if bool(g["cols"]["in_balance"].values[-1]):
        return "BALANCE"
    return "TRANSITION"

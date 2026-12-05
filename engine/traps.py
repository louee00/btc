import numpy as np

import config
from engine.utils import atr, zscore, find_pivots

SWEEP_TYPES = ("SWEEP", "STOP_HUNT", "FAILED_BREAKOUT", "ACCUM_TRAP", "DIST_TRAP")


def _ev(kind, idx, d, level, price, strength, note=""):
    return {"type": kind, "idx": int(idx), "dir": int(d), "level": float(level), "price": float(price),
            "strength": float(min(100.0, max(0.0, strength))), "note": note}


def analyze(df):
    n = len(df)
    o, h, l, c = df["open"].values, df["high"].values, df["low"].values, df["close"].values
    a = atr(df, config.ATR_PERIOD).values
    aref = atr(df, 50).values
    vz = zscore(df["volume"], config.Z_WINDOW).values
    dr = df["delta_ratio"].values

    pools = []
    for kind, i, conf, price in find_pivots(df, config.PIVOT_N):
        pools.append({"side": kind, "idx": i, "conf": conf, "price": price, "eq": False, "swept": None})
    for p in pools:
        for q in pools:
            if (q is not p and q["side"] == p["side"] and abs(q["idx"] - p["idx"]) >= 2
                    and abs(q["price"] - p["price"]) / p["price"] <= config.EQ_TOL):
                p["eq"] = True
                break

    events = []
    pending = []
    for t in range(config.PIVOT_N + 1, n):
        at = max(a[t], 1e-9)
        rng = max(h[t] - l[t], 1e-9)

        still = []
        for pb in pending:
            if t - pb["t"] > 3:
                continue
            base = 45 + 20 * float(pb["eq"]) + 15 * min(max(vz[t], 0) / 2, 1)
            if pb["side"] == "high" and c[t] < pb["level"]:
                events.append(_ev("FAILED_BREAKOUT", t, -1, pb["level"], h[pb["t"]:t + 1].max(), base,
                                  "Breakout above liquidity failed; closed back below"))
                continue
            if pb["side"] == "low" and c[t] > pb["level"]:
                events.append(_ev("FAILED_BREAKOUT", t, 1, pb["level"], l[pb["t"]:t + 1].min(), base,
                                  "Breakdown below liquidity failed; closed back above"))
                continue
            still.append(pb)
        pending = still

        for p in pools:
            if p["swept"] is not None or p["conf"] >= t:
                continue
            if p["side"] == "high" and h[t] > p["price"]:
                p["swept"] = t
                pen = h[t] - p["price"]
                if c[t] < p["price"]:
                    wick = h[t] - max(o[t], c[t])
                    body = abs(c[t] - o[t])
                    hunt = pen >= 0.15 * at and wick >= 1.5 * max(body, 0.1 * at) and vz[t] > 0.8
                    s = (35 + 20 * min(pen / at / 0.5, 1) + 20 * min(max(vz[t], 0) / 2, 1)
                         + 15 * float(p["eq"]) + 10 * min(wick / rng, 1) + (10 if hunt else 0))
                    events.append(_ev("STOP_HUNT" if hunt else "SWEEP", t, -1, p["price"], h[t], s,
                                      "Buy-side liquidity swept, rejected"))
                else:
                    pending.append({"side": "high", "level": p["price"], "t": t, "eq": p["eq"]})
            elif p["side"] == "low" and l[t] < p["price"]:
                p["swept"] = t
                pen = p["price"] - l[t]
                if c[t] > p["price"]:
                    wick = min(o[t], c[t]) - l[t]
                    body = abs(c[t] - o[t])
                    hunt = pen >= 0.15 * at and wick >= 1.5 * max(body, 0.1 * at) and vz[t] > 0.8
                    s = (35 + 20 * min(pen / at / 0.5, 1) + 20 * min(max(vz[t], 0) / 2, 1)
                         + 15 * float(p["eq"]) + 10 * min(wick / rng, 1) + (10 if hunt else 0))
                    events.append(_ev("STOP_HUNT" if hunt else "SWEEP", t, 1, p["price"], l[t], s,
                                      "Sell-side liquidity swept, rejected"))
                else:
                    pending.append({"side": "low", "level": p["price"], "t": t, "eq": p["eq"]})

    # engineered compression zones
    zones = []
    cur = None
    W = config.COMP_WINDOW
    for t in range(W, n):
        s = t - W + 1
        hi, lo = h[s:t + 1].max(), l[s:t + 1].min()
        if (hi - lo) <= config.COMP_RANGE_ATR * aref[t] and (h[s:t + 1] - l[s:t + 1]).mean() <= config.COMP_BAR_ATR * aref[t]:
            if cur is not None and t - cur["end"] <= 1:
                cur["end"] = t
                cur["hi"] = float(max(cur["hi"], hi))
                cur["lo"] = float(min(cur["lo"], lo))
            else:
                if cur is not None:
                    zones.append(cur)
                cur = {"start": s, "end": t, "hi": float(hi), "lo": float(lo), "trap": None}
    if cur is not None:
        zones.append(cur)

    # accumulation / distribution traps out of compression
    for z in zones:
        for t in range(z["end"] + 1, min(z["end"] + config.TRAP_WINDOW, n - 1) + 1):
            at = max(a[t], 1e-9)
            if l[t] < z["lo"] and c[t] > z["lo"]:
                pen = z["lo"] - l[t]
                s = 50 + 25 * min(pen / at, 1) + 15 * min(max(vz[t], 0) / 2, 1) + (10 if dr[t] > -0.25 else 0)
                events.append(_ev("ACCUM_TRAP", t, 1, z["lo"], l[t], s, "Spring below compression, reclaimed"))
                z["trap"] = "ACCUM"
                break
            if h[t] > z["hi"] and c[t] < z["hi"]:
                pen = h[t] - z["hi"]
                s = 50 + 25 * min(pen / at, 1) + 15 * min(max(vz[t], 0) / 2, 1) + (10 if dr[t] < 0.25 else 0)
                events.append(_ev("DIST_TRAP", t, -1, z["hi"], h[t], s, "Upthrust above compression, rejected"))
                z["trap"] = "DIST"
                break

    best = {}
    for e in events:
        k = (e["idx"], e["dir"], e["type"])
        if k not in best or e["strength"] > best[k]["strength"]:
            best[k] = e
    events = sorted(best.values(), key=lambda e: (e["idx"], e["type"]))
    return {"events": events, "pools": pools, "zones": zones}

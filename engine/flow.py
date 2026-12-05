import time

import numpy as np
import pandas as pd

import config
from engine.utils import atr, clip
from engine.traps import SWEEP_TYPES


def _broken(direction, lo, hi, start, c):
    for t in range(start, len(c)):
        if direction == 1 and c[t] < lo:
            return t
        if direction == -1 and c[t] > hi:
            return t
    return None


def analyze(d, tr, g):
    n = len(d)
    o, h, l, c = (d[k].values for k in ("open", "high", "low", "close"))
    a = atr(d, config.ATR_PERIOD).values
    vz = d["vol_z"].values
    rng = np.maximum(h - l, 1e-9)
    body = c - o
    clv = (2 * c - h - l) / rng
    eff = np.abs(body) / rng
    dr = d["delta_ratio"].values

    # imbalance pressure score
    bar_p = 0.5 * np.clip(dr / 0.3, -1, 1) + 0.3 * clv + 0.2 * np.sign(body) * eff
    pressure = np.clip(pd.Series(bar_p).ewm(span=config.PRESSURE_SPAN, adjust=False).mean().values * 100.0, -100, 100)

    # order blocks from displacement legs
    zones = []
    for leg in g["legs"]:
        if leg["disp"] < config.OB_MIN_DISP:
            continue
        s, dd = leg["start"], leg["dir"]
        cand = None
        for k in range(s - 1, max(s - 4, -1), -1):
            if np.sign(c[k] - o[k]) == -dd:
                cand = k
                break
        if cand is None:
            continue
        lo, hi = float(l[cand]), float(h[cand])
        zones.append({"kind": "OB", "dir": dd, "idx": cand, "created": leg["end"], "lo": lo, "hi": hi,
                      "broken": _broken(dd, lo, hi, leg["end"] + 1, c), "disp": leg["disp"]})

    # absorption zones
    for t in range(n):
        ab = int(d["absorb"].values[t])
        if ab != 0:
            lo, hi = float(l[t]), float(h[t])
            zones.append({"kind": "ABS", "dir": ab, "idx": t, "created": t, "lo": lo, "hi": hi,
                          "broken": _broken(ab, lo, hi, t + 1, c), "disp": 0.0})
    zones.sort(key=lambda z: z["created"])

    # momentum ignition attempts
    ign = []
    for t in range(7, n):
        ap = a[t - 1]
        if (abs(body[t]) >= config.IGN_BODY_ATR * ap and vz[t] >= config.IGN_VOL_Z
                and (h[t - 6:t].max() - l[t - 6:t].min()) <= config.IGN_COMP_ATR * ap):
            dd = int(np.sign(body[t]))
            ign.append({"type": "IGNITION", "idx": t, "dir": dd, "strength": 50.0, "level": float(o[t]),
                        "price": float(c[t]), "note": "Momentum ignition out of compression"})
            if t + 1 < n:
                mid = (o[t] + c[t]) / 2.0
                if (c[t + 1] - mid) * dd < 0:
                    ign.append({"type": "IGNITION_FAILED", "idx": t + 1, "dir": -dd, "strength": 60.0,
                                "level": float(o[t]), "price": float(c[t + 1]), "note": "Ignition failed; trap"})
                elif (c[t + 1] - c[t]) * dd >= 0:
                    ign.append({"type": "IGNITION_CONFIRMED", "idx": t + 1, "dir": dd, "strength": 60.0,
                                "level": float(o[t]), "price": float(c[t + 1]), "note": "Ignition followed through"})

    # synthetic smart-money footprint
    ev = np.zeros(n)
    for e in tr["events"]:
        if e["type"] in SWEEP_TYPES:
            ev[e["idx"]] += e["dir"] * e["strength"] * 0.8
    for z in zones:
        if z["kind"] == "ABS":
            ev[z["idx"]] += z["dir"] * 60
        else:
            ev[z["created"]] += z["dir"] * 40
    for e in ign:
        if e["type"] != "IGNITION":
            ev[e["idx"]] += e["dir"] * 50
    ev_s = np.zeros(n)
    for t in range(n):
        ev_s[t] = (0.8 * ev_s[t - 1] if t > 0 else 0.0) + ev[t]
    ev_s = np.clip(ev_s, -100, 100)
    whale_s = pd.Series(d["whale_dir"].values * d["whale_score"].values).ewm(span=4, adjust=False).mean().values
    sm = np.clip(0.35 * whale_s + 0.30 * pressure + 0.35 * ev_s, -100, 100)
    bias = np.where(sm >= config.SM_CONFIRM, "ACCUMULATING", np.where(sm <= -config.SM_CONFIRM, "DISTRIBUTING", "NEUTRAL"))

    cols = pd.DataFrame({"pressure": pressure, "sm_score": sm, "sm_bias": bias})
    return {"zones": zones, "ignitions": ign, "cols": cols}


def live_flow(depth_state, trades):
    tape = 0.0
    if trades is not None and not trades.empty:
        b = float(trades.loc[trades["taker_buy"], "usd"].sum())
        s = float(trades.loc[~trades["taker_buy"], "usd"].sum())
        tape = (b - s) / (b + s) if (b + s) > 0 else 0.0
    dimb = 0.0
    ice = 0
    if depth_state:
        dimb = depth_state["snap"]["imb"]
        now = time.time()
        for e in depth_state["events"]:
            if now - e["ts"] <= config.EVENT_TTL_SEC and e["kind"].startswith("ICEBERG"):
                ice += e["bias"]
    score = clip(100 * (0.45 * tape + 0.35 * dimb) + 10 * clip(ice, -2, 2), -100, 100)
    label = "BUYING" if score >= 25 else "SELLING" if score <= -25 else "NEUTRAL"
    return {"score": float(score), "tape": float(tape), "depth_imb": float(dimb), "iceberg": int(ice), "label": label}

import time
from collections import deque

import numpy as np
import pandas as pd

import config
from engine.utils import zscore


def analyze_candles(df):
    """Liquidity-impact anomalies, absorption and synthetic whale footprint per candle."""
    d = df.copy()
    rng = (d["high"] - d["low"]).replace(0, np.nan)
    d["tsell"] = d["volume"] - d["taker_buy_base"]
    d["delta"] = d["taker_buy_base"] - d["tsell"]
    d["delta_ratio"] = (d["delta"] / d["volume"].replace(0, np.nan)).fillna(0.0)
    d["clv"] = ((2 * d["close"] - d["high"] - d["low"]) / rng).fillna(0.0)
    d["vol_z"] = zscore(d["volume"], config.Z_WINDOW)
    avg_trade = (d["volume"] / d["trades"].replace(0, np.nan)).fillna(0.0)
    d["size_z"] = zscore(avg_trade, config.Z_WINDOW)

    impact = (rng / d["close"]) / d["quote_volume"].replace(0, np.nan)
    impact = impact.replace([np.inf, -np.inf], np.nan)
    li = np.log(impact.clip(lower=1e-18))
    li = li.fillna(li.median() if li.notna().any() else 0.0)
    d["impact_z"] = zscore(li, config.Z_WINDOW)

    ab_buy = (d["vol_z"] > 0.8) & (d["impact_z"] < 0) & (d["delta_ratio"] < 0) & (d["clv"] > 0.2)
    ab_sell = (d["vol_z"] > 0.8) & (d["impact_z"] < 0) & (d["delta_ratio"] > 0) & (d["clv"] < -0.2)
    d["absorb"] = np.where(ab_buy, 1, np.where(ab_sell, -1, 0))
    d["impact_anom"] = (d["impact_z"].abs() > 2) & (d["vol_z"] > 1.0)

    body = d["close"] - d["open"]
    agree = np.sign(d["delta_ratio"]) == np.sign(body)
    d["whale_dir"] = np.where(d["absorb"] != 0, d["absorb"],
                              np.where(agree, np.sign(d["delta_ratio"]), 0)).astype(int)

    score = (0.35 * np.clip(d["vol_z"] / 3.0, 0, 1)
             + 0.20 * np.clip(d["impact_z"].abs() / 3.0, 0, 1)
             + 0.20 * np.clip(d["delta_ratio"].abs() / 0.35, 0, 1)
             + 0.15 * np.clip(d["size_z"] / 3.0, 0, 1)
             + 0.10 * (d["absorb"] != 0).astype(float)) * 100.0
    d["whale_score"] = score.fillna(0.0)
    d["whale"] = d["whale_score"] >= config.WHALE_MIN_SCORE
    return d


def detect_iceberg(trades, depth, mid):
    """Hidden-order absorption: traded volume at a price far above displayed liquidity while price holds."""
    events = []
    if trades is None or trades.empty or depth is None:
        return events
    b = config.WALL_BUCKET
    t = trades.copy()
    t["bucket"] = (t["price"] / b).round() * b
    bids, asks = depth["bids"], depth["asks"]
    best_bid, best_ask = bids[0, 0], asks[0, 0]
    lim = mid * 0.003

    def shown(arr, bucket):
        m = np.abs(arr[:, 0] - bucket) <= b / 2
        return float((arr[m, 0] * arr[m, 1]).sum())

    sells = t[~t["taker_buy"]].groupby("bucket")["usd"].sum().sort_values(ascending=False)
    buys = t[t["taker_buy"]].groupby("bucket")["usd"].sum().sort_values(ascending=False)
    for bucket, usd in list(sells.items())[:6]:
        if (bucket <= mid and abs(bucket - mid) <= lim and usd >= config.ICEBERG_MIN_USD
                and best_bid >= bucket - b and usd >= config.ICEBERG_RATIO * max(shown(bids, bucket), 1.0)):
            events.append({"kind": "ICEBERG_BID", "side": "bid", "price": float(bucket), "usd": float(usd), "bias": 1,
                           "text": f"Hidden bid absorbing ${usd/1e6:.2f}M of sells at {bucket:,.0f}"})
    for bucket, usd in list(buys.items())[:6]:
        if (bucket >= mid and abs(bucket - mid) <= lim and usd >= config.ICEBERG_MIN_USD
                and best_ask <= bucket + b and usd >= config.ICEBERG_RATIO * max(shown(asks, bucket), 1.0)):
            events.append({"kind": "ICEBERG_ASK", "side": "ask", "price": float(bucket), "usd": float(usd), "bias": -1,
                           "text": f"Hidden offer absorbing ${usd/1e6:.2f}M of buys at {bucket:,.0f}"})
    return events[:3]


class DepthTracker:
    """Stateful live order-book watcher: walls, sudden depth changes, pulled walls, icebergs."""

    def __init__(self):
        self.hist = deque(maxlen=config.DEPTH_HISTORY)
        self.prev_walls = {}
        self.events = deque(maxlen=80)
        self.last_iceberg_key = set()

    @staticmethod
    def _bucket(p):
        return round(p / config.WALL_BUCKET) * config.WALL_BUCKET

    def _walls(self, arr, side):
        usd = arr[:, 0] * arr[:, 1]
        if len(usd) < 20:
            return {}
        thr = max(usd.mean() + config.WALL_Z * usd.std(), config.WALL_MIN_USD)
        out = {}
        for p, u in zip(arr[:, 0], usd):
            if u >= thr:
                k = (side, self._bucket(p))
                out[k] = out.get(k, 0.0) + float(u)
        return out

    def update(self, depth, trades=None):
        ts = time.time()
        bids, asks = depth["bids"], depth["asks"]
        best_bid, best_ask = float(bids[0, 0]), float(asks[0, 0])
        mid = (best_bid + best_ask) / 2.0
        lim = mid * config.DEPTH_BAND_PCT / 100.0
        bm = bids[:, 0] >= mid - lim
        am = asks[:, 0] <= mid + lim
        bid_usd = float((bids[bm, 0] * bids[bm, 1]).sum())
        ask_usd = float((asks[am, 0] * asks[am, 1]).sum())
        tot = bid_usd + ask_usd
        imb = (bid_usd - ask_usd) / tot if tot > 0 else 0.0
        snap = {"ts": ts, "mid": mid, "bid_usd": bid_usd, "ask_usd": ask_usd, "imb": imb}

        new_events = []
        ref = None
        for s in reversed(self.hist):
            if ts - s["ts"] >= config.DEPTH_REF_SECONDS:
                ref = s
                break
        if ref is not None:
            for side, key in (("bid", "bid_usd"), ("ask", "ask_usd")):
                old, new = ref[key], snap[key]
                if old > 0:
                    ch = (new - old) / old * 100.0
                    if abs(ch) >= config.DEPTH_CHANGE_PCT:
                        if side == "bid":
                            bias = 1 if ch > 0 else -1
                        else:
                            bias = -1 if ch > 0 else 1
                        new_events.append({"kind": "DEPTH_SHIFT", "side": side, "price": mid, "usd": new, "bias": bias,
                                           "text": f"{side.upper()} depth {ch:+.0f}% in ~{int(ts - ref['ts'])}s (${new/1e6:.1f}M)"})

        cur_walls = {}
        cur_walls.update(self._walls(bids, "bid"))
        cur_walls.update(self._walls(asks, "ask"))
        lo_px, hi_px = float(bids[-1, 0]), float(asks[-1, 0])
        for k, usd in cur_walls.items():
            if k not in self.prev_walls and self.prev_walls:
                bias = 1 if k[0] == "bid" else -1
                new_events.append({"kind": "WALL_ADDED", "side": k[0], "price": k[1], "usd": usd, "bias": bias,
                                   "text": f"{k[0].upper()} wall ${usd/1e6:.2f}M appeared at {k[1]:,.0f}"})
        for k, usd in self.prev_walls.items():
            if k not in cur_walls and lo_px < k[1] < hi_px:
                pulled = (k[0] == "bid" and best_bid > k[1]) or (k[0] == "ask" and best_ask < k[1])
                if pulled:
                    bias = -1 if k[0] == "bid" else 1
                    new_events.append({"kind": "WALL_PULLED", "side": k[0], "price": k[1], "usd": usd, "bias": bias,
                                       "text": f"{k[0].upper()} wall ${usd/1e6:.2f}M pulled at {k[1]:,.0f} (spoof/withdrawal)"})
                else:
                    bias = -1 if k[0] == "bid" else 1
                    new_events.append({"kind": "WALL_CONSUMED", "side": k[0], "price": k[1], "usd": usd, "bias": bias,
                                       "text": f"{k[0].upper()} wall ${usd/1e6:.2f}M consumed at {k[1]:,.0f}"})
        self.prev_walls = cur_walls

        ice = detect_iceberg(trades, depth, mid)
        for e in ice:
            key = (e["kind"], e["price"])
            if key not in self.last_iceberg_key:
                new_events.append(e)
        self.last_iceberg_key = {(e["kind"], e["price"]) for e in ice}

        for e in new_events:
            e["ts"] = ts
            self.events.append(e)
        self.hist.append(snap)

        walls = [{"side": k[0], "price": k[1], "usd": u} for k, u in cur_walls.items()]
        walls.sort(key=lambda w: -w["usd"])
        return {"snap": snap, "walls": walls[:10], "events": list(self.events), "new_events": new_events}

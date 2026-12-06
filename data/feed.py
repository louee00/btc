import time

import numpy as np
import pandas as pd
import requests

import config

_session = requests.Session()
_active = None


def _get(path, params=None):
    global _active
    order = ([_active] if _active else []) + [e for e in config.ENDPOINTS if e != _active]
    errs = []
    t0 = time.time()
    for base in order:
        if time.time() - t0 > config.TOTAL_DEADLINE:
            break
        try:
            r = _session.get(base + path, params=params, timeout=config.HTTP_TIMEOUT)
            if r.status_code == 200:
                _active = base
                return r.json()
            errs.append(f"{base.replace('https://', '')} HTTP {r.status_code}")
        except requests.RequestException as e:
            errs.append(f"{base.replace('https://', '')} {type(e).__name__}")
    raise RuntimeError("Cannot reach Binance (" + "; ".join(errs) + ")")


def diagnose():
    lines = []
    for base in config.ENDPOINTS:
        t0 = time.time()
        try:
            r = _session.get(base + "/api/v3/ping", timeout=config.HTTP_TIMEOUT)
            lines.append(f"{base}: HTTP {r.status_code} in {time.time() - t0:.1f}s")
        except Exception as e:
            lines.append(f"{base}: FAILED {type(e).__name__} after {time.time() - t0:.1f}s")
    return "\n".join(lines)


def get_klines(limit=config.CANDLE_LIMIT):
    raw = _get("/api/v3/klines", {"symbol": config.SYMBOL, "interval": config.INTERVAL, "limit": limit})
    cols = ["open_time", "open", "high", "low", "close", "volume", "close_time", "quote_volume",
            "trades", "taker_buy_base", "taker_buy_quote", "ignore"]
    df = pd.DataFrame(raw, columns=cols)
    for c in ["open", "high", "low", "close", "volume", "quote_volume", "taker_buy_base", "taker_buy_quote"]:
        df[c] = df[c].astype(float)
    df["trades"] = df["trades"].astype(int)
    df["open_time"] = df["open_time"].astype("int64")
    df["time"] = pd.to_datetime(df["open_time"], unit="ms")
    return df.drop(columns=["ignore"]).reset_index(drop=True)


def get_depth(limit=config.DEPTH_LIMIT):
    raw = _get("/api/v3/depth", {"symbol": config.SYMBOL, "limit": limit})
    bids = np.array(raw["bids"], dtype=float)
    asks = np.array(raw["asks"], dtype=float)
    return {"bids": bids, "asks": asks}


def get_trades(limit=config.TRADES_LIMIT):
    raw = _get("/api/v3/aggTrades", {"symbol": config.SYMBOL, "limit": limit})
    if not raw:
        return pd.DataFrame(columns=["price", "qty", "time", "buyer_maker", "usd", "taker_buy"])
    df = pd.DataFrame(raw).rename(columns={"p": "price", "q": "qty", "T": "time", "m": "buyer_maker"})
    df = df[["price", "qty", "time", "buyer_maker"]].copy()
    df["price"] = df["price"].astype(float)
    df["qty"] = df["qty"].astype(float)
    df["usd"] = df["price"] * df["qty"]
    df["taker_buy"] = ~df["buyer_maker"].astype(bool)
    return df


def get_price():
    raw = _get("/api/v3/ticker/price", {"symbol": config.SYMBOL})
    return float(raw["price"])


def snapshot():
    klines = get_klines()
    out = {"klines": klines, "depth": None, "trades": None,
           "price": float(klines["close"].iloc[-1]), "endpoint": _active, "errors": []}
    for key, fn in (("depth", get_depth), ("trades", get_trades)):
        try:
            out[key] = fn()
        except Exception as e:
            out["errors"].append(f"{key}: {e}")
    try:
        out["price"] = get_price()
    except Exception as e:
        out["errors"].append(f"price: {e}")
    out["endpoint"] = _active
    return out

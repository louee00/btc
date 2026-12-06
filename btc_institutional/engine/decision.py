import numpy as np

import config
from engine.traps import SWEEP_TYPES
from engine.utils import clip


def _act(items, t, cre, end):
    return [x for x in items if x[cre] <= t and (x[end] is None or x[end] > t)]


def _plan(ctx, t, d, sw):
    df = ctx["df"]
    a = ctx["a"][t]
    s0 = max(0, t - config.SWEEP_LOOKBACK)
    h, l, c = df["high"].values, df["low"].values, df["close"].values
    entry = float(c[t])
    if d == 1:
        sl = float(l[s0:t + 1].min()) - config.STOP_BUFFER_ATR * a
    else:
        sl = float(h[s0:t + 1].max()) + config.STOP_BUFFER_ATR * a
    risk = (entry - sl) * d
    if risk <= 0 or risk > config.MAX_RISK_ATR * a:
        return None, "Stop distance invalid or too wide for a scalp"

    cands = []
    for p in _act(ctx["traps"]["pools"], t, "conf", "swept"):
        tag = " (equal levels)" if p["eq"] else ""
        if d == 1 and p["side"] == "high" and p["price"] > entry:
            cands.append((p["price"], "buy-side liquidity pool" + tag))
        if d == -1 and p["side"] == "low" and p["price"] < entry:
            cands.append((p["price"], "sell-side liquidity pool" + tag))
    for g in _act(ctx["gib"]["fvgs"], t, "created", "filled"):
        if d == 1 and g["dir"] == -1 and g["lo"] > entry:
            cands.append((g["lo"], "gap fill (bearish FVG)"))
        if d == -1 and g["dir"] == 1 and g["hi"] < entry:
            cands.append((g["hi"], "gap fill (bullish FVG)"))
    cands.sort(key=lambda x: abs(x[0] - entry))
    ok = [x for x in cands if config.MIN_RR * risk <= abs(x[0] - entry) <= config.MAX_TARGET_ATR * a]
    if ok:
        tp1, ttype = ok[0]
        farther = [x for x in cands if abs(x[0] - entry) > abs(tp1 - entry)]
        tp2 = farther[0][0] if farther else entry + d * 2.5 * risk
    else:
        tp1 = entry + d * 1.5 * risk
        ttype = "1.5R projection (no pool/gap in range)"
        tp2 = entry + d * 2.5 * risk
    rr = abs(tp1 - entry) / risk
    if rr < config.MIN_RR:
        return None, "Reward/risk below minimum"
    return {"entry": entry, "sl": float(sl), "tp1": float(tp1), "tp2": float(tp2), "risk": float(risk),
            "rr": float(rr), "target_type": ttype}, ""


def score_side(ctx, t, d):
    df = ctx["df"]
    a = ctx["a"][t]
    L = config.SWEEP_LOOKBACK
    s0 = max(0, t - L)
    c, h, l = df["close"].values, df["high"].values, df["low"].values
    press = float(df["pressure"].values[t])
    sm = float(df["sm_score"].values[t])

    sweeps = [e for e in ctx["traps"]["events"] if e["type"] in SWEEP_TYPES and e["dir"] == d and s0 <= e["idx"] <= t]
    sw = max(sweeps, key=lambda e: e["strength"]) if sweeps else None

    fv = [g for g in _act(ctx["gib"]["fvgs"], t, "created", "filled")
          if g["dir"] == d and sw is not None and g["created"] >= sw["idx"]]
    imb_ok = (len(fv) > 0 and press * d > 0) or press * d >= config.PRESSURE_STRONG

    rh, rl, tol = h[s0:t + 1].max(), l[s0:t + 1].min(), 0.2 * a
    zones = [z for z in _act(ctx["flow"]["zones"], t, "created", "broken") if z["dir"] == d]
    aligned = []
    for z in zones:
        if rh >= z["lo"] - tol and rl <= z["hi"] + tol:
            if (d == 1 and c[t] >= z["lo"] - tol) or (d == -1 and c[t] <= z["hi"] + tol):
                aligned.append(z)
    ob_ok = len(aligned) > 0

    ws = df["whale_score"].values[s0:t + 1]
    wd = df["whale_dir"].values[s0:t + 1]
    wmask = (wd == d) & (ws >= config.WHALE_CONFIRM)
    wbest = float(ws[wmask].max()) if wmask.any() else 0.0
    inst_ok = wbest > 0 or sm * d >= config.SM_CONFIRM

    gl = [g for g in ctx["gib"]["legs"] if g["dir"] == d and g["end"] <= t and t - g["end"] <= 4]
    in_bal = bool(ctx["gib"]["cols"]["in_balance"].values[t])
    gib_pts = 10 if gl else (4 if in_bal else 0)

    conf = 0.0
    if sw is not None:
        conf += 22 * sw["strength"] / 100.0
    if imb_ok:
        conf += 10 + 8 * clip(press * d / 60.0, 0, 1)
    if ob_ok:
        conf += 18
    conf += 17 * wbest / 100.0
    conf += 15 * clip(sm * d / 60.0, 0, 1)
    conf += gib_pts
    pen = 0
    if press * d < -15:
        pen += 12
    if sw is not None and (c[t] - sw["level"]) * d > 2.5 * a:
        pen += 10
    if sm * d < -25:
        pen += 8
    conf = clip(conf - pen, 0, 100)

    checks = {"sweep": sw is not None, "imbalance": bool(imb_ok), "order_block": ob_ok, "institutional": bool(inst_ok)}
    res = {"dir": d, "confidence": round(conf, 1), "checks": checks, "sweep": sw, "zones": aligned,
           "whale": wbest, "press": press, "sm": sm, "status": "NO SETUP", "reason": "", "plan": None, "t": t}
    core = checks["sweep"] and checks["imbalance"] and checks["order_block"]
    if core and not inst_ok:
        res["status"] = "AVOID"
        res["reason"] = "No institutional confirmation (no whale footprint or smart-money flow behind the setup)"
    elif core and inst_ok:
        plan, why = _plan(ctx, t, d, sw)
        if plan is None:
            res["status"], res["reason"] = "AVOID", why
        elif conf >= config.MIN_CONFIDENCE:
            res["status"], res["plan"] = "ENTER", plan
            res["reason"] = "Sweep + imbalance + order block aligned with institutional confirmation"
        else:
            res["status"] = "AVOID"
            res["reason"] = f"Confidence {conf:.0f} below threshold {config.MIN_CONFIDENCE}"
            res["plan"] = plan
    elif sum(checks.values()) >= 2:
        missing = [k.replace("_", " ") for k, v in checks.items() if not v]
        res["status"] = "WATCH"
        res["reason"] = "Waiting for: " + ", ".join(missing)
    return res


def evaluate(ctx, t):
    best = None
    for d in (1, -1):
        r = score_side(ctx, t, d)
        rank = (r["status"] == "ENTER", r["confidence"])
        if best is None or rank > (best["status"] == "ENTER", best["confidence"]):
            best = r
    return best


def _check_exit(ctx, tr, t):
    df = ctx["df"]
    h, l, c = df["high"].values, df["low"].values, df["close"].values
    d = tr["dir"]
    held = t - tr["entry_idx"]

    def out(price, reason):
        return {"exit_idx": t, "exit": float(price), "reason": reason,
                "r": float((price - tr["entry"]) * d / tr["risk"]), "bars": held}

    if (d == 1 and l[t] <= tr["sl"]) or (d == -1 and h[t] >= tr["sl"]):
        return out(tr["sl"], "STOP")
    if (d == 1 and h[t] >= tr["tp1"]) or (d == -1 and l[t] <= tr["tp1"]):
        return out(tr["tp1"], "TARGET: " + tr["target_type"])
    if df["whale_dir"].values[t] == -d and df["whale_score"].values[t] >= 60:
        return out(c[t], "EXIT: opposing whale flow")
    for e in ctx["ev_by"].get(t, []):
        if e["type"] in SWEEP_TYPES and e["dir"] == -d and e["strength"] >= 55:
            return out(c[t], "EXIT: opposing liquidity sweep")
    if df["pressure"].values[t] * d <= config.FLIP_PRESSURE:
        return out(c[t], "EXIT: imbalance pressure flipped")
    if held >= config.MAX_HOLD_BARS:
        return out(c[t], "EXIT: time stop")
    return None


def replay(ctx):
    """Causal walk-forward over closed candles: produces historical scalps and the currently open one."""
    n = ctx["n"]
    trades = []
    open_tr = None
    for t in range(config.WARMUP_BARS, n):
        if open_tr is not None:
            ex = _check_exit(ctx, open_tr, t)
            if ex:
                tr = dict(open_tr)
                tr.update(ex)
                trades.append(tr)
                open_tr = None
            continue
        sig = evaluate(ctx, t)
        if sig["status"] == "ENTER":
            pl = sig["plan"]
            open_tr = {"dir": sig["dir"], "entry_idx": t, "entry": pl["entry"], "sl": pl["sl"], "tp1": pl["tp1"],
                       "tp2": pl["tp2"], "target_type": pl["target_type"], "risk": pl["risk"], "rr": pl["rr"],
                       "confidence": sig["confidence"], "sweep": sig["sweep"]["type"]}
    return {"trades": trades, "open": open_tr}


def live_view(ctx, forming, price, lf):
    n = ctx["n"]
    t = n - 1
    a = ctx["a"][t]
    tr = ctx["replay"]["open"]
    if tr is not None:
        d = tr["dir"]
        held = t - tr["entry_idx"]
        pnl = (price - tr["entry"]) * d / tr["risk"]
        fh, fl = float(forming["high"]), float(forming["low"])
        notes = []
        action = "ENTER NOW" if held == 0 else "HOLD"
        stop_hit = fl <= tr["sl"] if d == 1 else fh >= tr["sl"]
        tp_hit = fh >= tr["tp1"] if d == 1 else fl <= tr["tp1"]
        if stop_hit:
            action = "EXIT NOW"
            notes.append("Stop level traded on the live candle.")
        elif tp_hit:
            action = "TAKE PROFIT"
            notes.append("Target traded: " + tr["target_type"])
        else:
            if abs(tr["tp1"] - price) <= 0.25 * a:
                action = "PREPARE EXIT"
                notes.append("Price is at the target: " + tr["target_type"])
            if lf is not None and lf["score"] * d <= -50:
                action = "EXIT / CAUTION"
                notes.append("Live order-flow has turned against the position.")
            notes.append(f"Time stop in {max(config.MAX_HOLD_BARS - held, 0)} bars.")
        side = "LONG" if d == 1 else "SHORT"
        return {"mode": "ACTIVE", "dir": d, "action": action, "headline": f"SCALP {side}: {action}", "trade": tr,
                "pnl_r": float(pnl), "held": held, "notes": notes, "confidence": tr["confidence"]}
    sig = evaluate(ctx, t)
    return {"mode": "IDLE", "sig": sig, "headline": sig["status"], "confidence": sig["confidence"]}

import config
from engine import whale, traps, gib, flow, decision
from engine.utils import atr


def build_context(raw):
    closed = raw.iloc[:-1].reset_index(drop=True)
    if len(closed) < config.WARMUP_BARS + 20:
        raise RuntimeError("Not enough candles for analysis")
    d = whale.analyze_candles(closed)
    tr = traps.analyze(d)
    g = gib.analyze(d)
    for col in g["cols"].columns:
        d[col] = g["cols"][col].values
    fl = flow.analyze(d, tr, g)
    for col in fl["cols"].columns:
        d[col] = fl["cols"][col].values
    ev_by = {}
    for e in tr["events"] + fl["ignitions"]:
        ev_by.setdefault(e["idx"], []).append(e)
    ctx = {"df": d, "a": atr(d, config.ATR_PERIOD).values, "traps": tr, "gib": g, "flow": fl,
           "n": len(d), "ev_by": ev_by}
    ctx["replay"] = decision.replay(ctx)
    ctx["gib_state"] = gib.state(g, len(d))
    return ctx

import sys
import time

import config
from data import feed
from engine import decision, flow, pipeline
from engine.whale import DepthTracker


def run_once(tracker):
    snap = feed.snapshot()
    raw = snap["klines"]
    ctx = pipeline.build_context(raw)
    dstate = tracker.update(snap["depth"], snap["trades"]) if snap["depth"] is not None else None
    lf = flow.live_flow(dstate, snap["trades"])
    view = decision.live_view(ctx, raw.iloc[-1], snap["price"], lf)
    t = ctx["n"] - 1
    df = ctx["df"]
    print("=" * 70)
    print(f"{config.SYMBOL} {config.INTERVAL} | price {snap['price']:,.2f} | last closed {raw['time'].iloc[-2]} UTC")
    print(f"structure: {ctx['gib_state']} | pressure {df['pressure'].values[t]:+.0f} | smart-money {df['sm_score'].values[t]:+.0f} "
          f"({df['sm_bias'].values[t]}) | live flow {lf['score']:+.0f} ({lf['label']})")
    if view["mode"] == "ACTIVE":
        tr = view["trade"]
        print(f"{view['headline']} | entry {tr['entry']:,.1f} SL {tr['sl']:,.1f} TP1 {tr['tp1']:,.1f} ({tr['target_type']}) "
              f"| P/L {view['pnl_r']:+.2f}R | conf {tr['confidence']:.0f}%")
        for n_ in view["notes"]:
            print("  -", n_)
    else:
        sig = view["sig"]
        print(f"{sig['status']} | conf {sig['confidence']:.0f}% | checks {sig['checks']}")
        if sig["reason"]:
            print("  -", sig["reason"])


if __name__ == "__main__":
    tracker = DepthTracker()
    watch = "--watch" in sys.argv
    while True:
        try:
            run_once(tracker)
        except Exception as e:
            print("error:", e)
        if not watch:
            break
        time.sleep(15)

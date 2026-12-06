import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

import config

VIEW = 130
GREEN = "#26a69a"
RED = "#ef5350"
LABELS = {"SWEEP": "SWEEP", "STOP_HUNT": "HUNT", "FAILED_BREAKOUT": "FBO", "ACCUM_TRAP": "ACC", "DIST_TRAP": "DIST"}
SWEEP_TYPES = tuple(LABELS.keys())


def build_figure(ctx, raw, depth_state, layers):
    layers = set(layers or [])
    n = ctx["n"]
    df = ctx["df"]
    a = ctx["a"]
    times = raw["time"].reset_index(drop=True)
    nr = len(raw)
    step = pd.Timedelta(seconds=config.INTERVAL_SEC)
    x_end = times.iloc[-1] + step * 6
    lo_i = max(0, nr - VIEW)
    a_last = float(a[-1])

    def tx(i):
        return times.iloc[int(min(max(i, 0), nr - 1))]

    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.78, 0.22], vertical_spacing=0.03)
    fig.add_trace(go.Candlestick(x=raw["time"], open=raw["open"], high=raw["high"], low=raw["low"], close=raw["close"],
                                 increasing_line_color=GREEN, decreasing_line_color=RED, name="BTC", showlegend=False),
                  row=1, col=1)

    def rect(x0, x1, y0, y1, fill, line=None):
        fig.add_shape(type="rect", x0=x0, x1=x1, y0=y0, y1=y1, fillcolor=fill, layer="below",
                      line=dict(width=1 if line else 0, color=line or fill, dash="dot"), row=1, col=1)

    def hline(x0, x1, y, color, width=1, dash="dot"):
        fig.add_shape(type="line", x0=x0, x1=x1, y0=y, y1=y, line=dict(color=color, width=width, dash=dash), row=1, col=1)

    def note(x, y, text, color="#cfd8dc", anchor="left", size=9):
        fig.add_annotation(x=x, y=y, text=text, showarrow=False, xanchor=anchor, font=dict(size=size, color=color),
                           row=1, col=1)

    # institutional buy / sell zones (order blocks + absorption)
    if "zones" in layers:
        for z in ctx["flow"]["zones"]:
            if z["created"] < n - VIEW or (z["broken"] is not None and z["broken"] < n - VIEW):
                continue
            x1 = tx(z["broken"]) if z["broken"] is not None else x_end
            col = "rgba(38,166,154,0.16)" if z["dir"] == 1 else "rgba(239,83,80,0.16)"
            ln = GREEN if z["dir"] == 1 else RED
            rect(tx(z["idx"]), x1, z["lo"], z["hi"], col, ln if z["broken"] is None else None)
            if z["broken"] is None:
                lab = ("OB " if z["kind"] == "OB" else "ABS ") + ("BUY" if z["dir"] == 1 else "SELL")
                note(x_end, (z["lo"] + z["hi"]) / 2, lab, ln)

    # fair value gaps
    if "fvg" in layers:
        for g in ctx["gib"]["fvgs"]:
            if g["created"] < n - VIEW:
                continue
            active = g["filled"] is None
            x1 = x_end if active else tx(g["filled"])
            base = "38,166,154" if g["dir"] == 1 else "239,83,80"
            rect(tx(g["start"]), x1, g["lo"], g["hi"], f"rgba({base},{0.22 if active else 0.07})")
            if active:
                note(tx(g["created"]), g["hi"], "FVG" + ("▲" if g["dir"] == 1 else "▼"), GREEN if g["dir"] == 1 else RED, size=8)

    # balance zones
    if "balance" in layers:
        for z in ctx["gib"]["balance"]:
            if z["end"] < n - VIEW:
                continue
            x1 = x_end if z["end"] >= n - 2 else tx(z["end"])
            rect(tx(z["start"]), x1, z["lo"], z["hi"], "rgba(144,164,174,0.12)", "#90a4ae")
            hline(tx(z["start"]), x1, z["poc"], "#ffd54f", 1, "dash")
            note(tx(z["start"]), z["hi"], "BALANCE", "#90a4ae", size=8)

    # impulse legs
    if "impulse" in layers:
        for dirn, color in ((1, GREEN), (-1, RED)):
            xs, ys, tx_, ty_, tt_ = [], [], [], [], []
            for lg in ctx["gib"]["legs"]:
                if lg["dir"] != dirn or lg["end"] < n - VIEW:
                    continue
                xs += [tx(lg["start"]), tx(lg["end"]), None]
                ys += [lg["p0"], lg["p1"], None]
                tx_.append(tx(lg["end"]))
                ty_.append(lg["p1"])
                tt_.append(f"{'↑' if dirn == 1 else '↓'}{lg['disp']:.1f}ATR")
            fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", line=dict(color=color, width=4), opacity=0.55,
                                     hoverinfo="skip", showlegend=False), row=1, col=1)
            fig.add_trace(go.Scatter(x=tx_, y=ty_, mode="text", text=tt_, textposition="top center" if dirn == 1 else "bottom center",
                                     textfont=dict(size=9, color=color), hoverinfo="skip", showlegend=False), row=1, col=1)

    # liquidity pools
    if "pools" in layers:
        shown = 0
        for p in sorted(ctx["traps"]["pools"], key=lambda p: -p["idx"]):
            if p["swept"] is not None or p["idx"] < n - VIEW or shown >= 14:
                continue
            col = "#ffb74d" if p["side"] == "high" else "#4fc3f7"
            hline(tx(p["idx"]), x_end, p["price"], col, 2 if p["eq"] else 1)
            note(x_end, p["price"], ("BSL" if p["side"] == "high" else "SSL") + (" eq" if p["eq"] else ""), col, size=8)
            shown += 1

    # sweeps, stop hunts, failed breakouts, traps
    if "sweeps" in layers:
        for dirn, color, sym in ((1, GREEN, "triangle-up"), (-1, RED, "triangle-down")):
            xs, ys, tt, hv = [], [], [], []
            for e in ctx["traps"]["events"]:
                if e["type"] in SWEEP_TYPES and e["dir"] == dirn and e["idx"] >= n - VIEW:
                    i = e["idx"]
                    ys.append(float(df["low"].values[i] - 0.45 * a[i]) if dirn == 1 else float(df["high"].values[i] + 0.45 * a[i]))
                    xs.append(tx(i))
                    tt.append(LABELS[e["type"]])
                    hv.append(f"{e['type']} @ {e['level']:,.0f}<br>strength {e['strength']:.0f}<br>{e['note']}")
            fig.add_trace(go.Scatter(x=xs, y=ys, mode="markers+text", text=tt, hovertext=hv, hoverinfo="text",
                                     textposition="bottom center" if dirn == 1 else "top center",
                                     textfont=dict(size=9, color=color), marker=dict(symbol=sym, size=11, color=color),
                                     showlegend=False), row=1, col=1)
        for z in ctx["traps"]["zones"]:
            if z["end"] >= n - VIEW:
                rect(tx(z["start"]), tx(z["end"]), z["lo"], z["hi"], "rgba(186,104,200,0.10)", "#ba68c8")
                note(tx(z["start"]), z["lo"], "COMPRESSION", "#ba68c8", size=8)

    # whale footprints
    if "whales" in layers:
        m = df["whale_score"].values >= config.WHALE_MIN_SCORE
        idx = [i for i in np.where(m)[0] if i >= n - VIEW]
        if idx:
            xs = [tx(i) for i in idx]
            ys, cols, sizes, hv = [], [], [], []
            for i in idx:
                dr = int(df["whale_dir"].values[i])
                ys.append(float(df["low"].values[i] - 0.9 * a[i]) if dr == 1 else float(df["high"].values[i] + 0.9 * a[i]))
                cols.append(GREEN if dr == 1 else RED if dr == -1 else "#b0bec5")
                s = float(df["whale_score"].values[i])
                sizes.append(8 + s / 6)
                hv.append(f"Whale footprint {s:.0f}<br>vol z {df['vol_z'].values[i]:.1f} | impact z {df['impact_z'].values[i]:.1f}"
                          f"<br>delta ratio {df['delta_ratio'].values[i]:+.2f}"
                          f"{'<br>ABSORPTION' if df['absorb'].values[i] != 0 else ''}")
            fig.add_trace(go.Scatter(x=xs, y=ys, mode="markers+text", text=["W"] * len(xs), hovertext=hv, hoverinfo="text",
                                     marker=dict(size=sizes, color=cols, opacity=0.55, line=dict(color="white", width=1)),
                                     textfont=dict(size=9, color="white"), showlegend=False), row=1, col=1)

    # ignition attempts
    if "ignition" in layers:
        xs, ys, tt, cols = [], [], [], []
        for e in ctx["flow"]["ignitions"]:
            if e["idx"] >= n - VIEW:
                xs.append(tx(e["idx"]))
                ys.append(e["price"])
                tt.append({"IGNITION": "IGN", "IGNITION_CONFIRMED": "IGN✓", "IGNITION_FAILED": "IGN✗"}[e["type"]])
                cols.append("#ffd54f" if e["type"] == "IGNITION" else GREEN if e["dir"] == 1 else RED)
        fig.add_trace(go.Scatter(x=xs, y=ys, mode="markers+text", text=tt, textposition="middle right",
                                 marker=dict(symbol="star", size=10, color=cols), textfont=dict(size=8, color="#ffd54f"),
                                 hoverinfo="skip", showlegend=False), row=1, col=1)

    # scalp entries / exits
    if "scalps" in layers:
        rp = ctx["replay"]
        trades = list(rp["trades"]) + ([rp["open"]] if rp["open"] else [])
        for tr in trades:
            if tr["entry_idx"] < n - VIEW:
                continue
            d = tr["dir"]
            fig.add_trace(go.Scatter(x=[tx(tr["entry_idx"])], y=[tr["entry"]], mode="markers+text",
                                     text=[f"{'LONG' if d == 1 else 'SHORT'} {tr['confidence']:.0f}%"],
                                     textposition="bottom center" if d == 1 else "top center",
                                     marker=dict(symbol="triangle-up" if d == 1 else "triangle-down", size=17,
                                                 color=GREEN if d == 1 else RED, line=dict(color="white", width=2)),
                                     textfont=dict(size=10, color="white"),
                                     hovertext=f"Entry {tr['entry']:,.0f} | SL {tr['sl']:,.0f} | TP {tr['tp1']:,.0f}<br>{tr['target_type']}",
                                     hoverinfo="text", showlegend=False), row=1, col=1)
            if "exit_idx" in tr:
                win = tr["r"] > 0
                fig.add_trace(go.Scatter(x=[tx(tr["entry_idx"]), tx(tr["exit_idx"])], y=[tr["entry"], tr["exit"]],
                                         mode="lines", line=dict(color="#eceff1", width=1, dash="dot"), hoverinfo="skip",
                                         showlegend=False), row=1, col=1)
                fig.add_trace(go.Scatter(x=[tx(tr["exit_idx"])], y=[tr["exit"]], mode="markers+text",
                                         text=[f"EXIT {tr['r']:+.1f}R"], textposition="top center",
                                         marker=dict(symbol="x", size=13, color=GREEN if win else RED, line=dict(color="white", width=1)),
                                         textfont=dict(size=9, color=GREEN if win else RED),
                                         hovertext=tr["reason"], hoverinfo="text", showlegend=False), row=1, col=1)
        if rp["open"]:
            tr = rp["open"]
            x0 = tx(tr["entry_idx"])
            hline(x0, x_end, tr["entry"], "#eceff1", 1, "solid")
            hline(x0, x_end, tr["sl"], RED, 2, "dash")
            hline(x0, x_end, tr["tp1"], GREEN, 2, "dash")
            hline(x0, x_end, tr["tp2"], GREEN, 1, "dot")
            note(x_end, tr["sl"], "SL", RED)
            note(x_end, tr["tp1"], "TP1 " + tr["target_type"].split(" (")[0], GREEN)
            note(x_end, tr["tp2"], "TP2", GREEN)

    # live depth walls
    if "depth" in layers and depth_state:
        for w in depth_state["walls"]:
            col = GREEN if w["side"] == "bid" else RED
            hline(tx(nr - 8), x_end, w["price"], col, 4, "solid")
            note(x_end, w["price"], f"${w['usd'] / 1e6:.1f}M", col, size=8)

    # live price
    hline(tx(nr - 20), x_end, float(raw["close"].iloc[-1]), "#ffffff", 1, "dot")

    # lower panel: pressure + smart-money score
    colors = [GREEN if v >= 0 else RED for v in df["pressure"].values]
    fig.add_trace(go.Bar(x=times.iloc[:n], y=df["pressure"], marker_color=colors, opacity=0.45, name="Imbalance pressure"),
                  row=2, col=1)
    fig.add_trace(go.Scatter(x=times.iloc[:n], y=df["sm_score"], mode="lines", line=dict(color="#ffd54f", width=2),
                             name="Smart-money score"), row=2, col=1)
    for y in (config.SM_CONFIRM, -config.SM_CONFIRM):
        fig.add_hline(y=y, line_dash="dot", line_color="#78909c", row=2, col=1)

    ymin = float(raw["low"].iloc[lo_i:].min()) - 1.5 * a_last
    ymax = float(raw["high"].iloc[lo_i:].max()) + 1.5 * a_last
    rp_open = ctx["replay"]["open"]
    if rp_open:
        ymin = min(ymin, rp_open["sl"] - a_last)
        ymax = max(ymax, rp_open["tp1"] + a_last) if rp_open["dir"] == 1 else ymax
        ymin = min(ymin, rp_open["tp1"] - a_last) if rp_open["dir"] == -1 else ymin

    fig.update_layout(template="plotly_dark", height=860, margin=dict(l=40, r=90, t=20, b=30),
                      xaxis_rangeslider_visible=False, xaxis2_rangeslider_visible=False,
                      legend=dict(orientation="h", y=1.02, x=0), paper_bgcolor="#0d1117", plot_bgcolor="#0d1117",
                      uirevision=str(int(raw["open_time"].iloc[-2])))
    fig.update_xaxes(range=[tx(lo_i), x_end], gridcolor="#1b222c")
    fig.update_yaxes(range=[ymin, ymax], row=1, col=1, gridcolor="#1b222c")
    fig.update_yaxes(range=[-100, 100], row=2, col=1, gridcolor="#1b222c")
    fig.update_xaxes(title_text="Time (UTC)", row=2, col=1)
    return fig

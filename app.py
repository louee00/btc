import base64
import hmac
import os
import threading
import time
from datetime import datetime, timezone

from dash import Dash, Input, Output, dcc, html, no_update
from flask import Response, request

import config
from data import feed
from engine import decision, flow, pipeline
from engine.whale import DepthTracker
from overlay import chart

STATE = {"ctx": None, "key": None, "tracker": DepthTracker(), "lock": threading.Lock(),
         "live": None, "live_ts": 0.0, "fail": None, "fail_ts": 0.0}

BG, PANEL, TXT, MUTED = "#0d1117", "#161b22", "#e6edf3", "#8b949e"
GREEN, RED, AMBER = "#26a69a", "#ef5350", "#ffd54f"

LAYER_OPTIONS = [
    ("sweeps", "Sweeps / traps"), ("pools", "Liquidity pools"), ("fvg", "Gaps (FVG)"), ("impulse", "Impulses"),
    ("balance", "Balance"), ("whales", "Whale footprints"), ("zones", "Inst. buy/sell zones"),
    ("ignition", "Ignition"), ("scalps", "Scalp entries/exits"), ("depth", "Live depth walls"),
]

app = Dash(__name__, title="BTC Institutional 15m")
server = app.server

APP_USER = os.environ.get("APP_USER", "")
APP_PASS = os.environ.get("APP_PASS", "")


@server.before_request
def _auth():
    if not APP_USER or not APP_PASS:
        return None
    if request.path == "/healthz":
        return None
    hdr = request.headers.get("Authorization", "")
    if hdr.startswith("Basic "):
        try:
            user, _, pw = base64.b64decode(hdr[6:]).decode("utf-8").partition(":")
            if hmac.compare_digest(user, APP_USER) and hmac.compare_digest(pw, APP_PASS):
                return None
        except Exception:
            pass
    return Response("Login required", 401, {"WWW-Authenticate": 'Basic realm="BTC Institutional"'})


@server.route("/diag")
def _diag():
    return Response(feed.diagnose(), mimetype="text/plain")


@server.route("/healthz")
def _healthz():
    return "ok"


app.layout = html.Div(
    style={"backgroundColor": BG, "color": TXT, "minHeight": "100vh", "padding": "12px",
           "fontFamily": "Inter, Segoe UI, Arial, sans-serif"},
    children=[
        html.Div(id="header", style={"display": "flex", "gap": "24px", "flexWrap": "wrap", "alignItems": "baseline",
                                     "marginBottom": "8px"}),
        html.Div(style={"display": "flex", "gap": "12px", "flexWrap": "wrap"}, children=[
            html.Div(id="signal", children="Loading live data from Binance...",
                     style={"flex": "1 1 380px", "backgroundColor": PANEL, "borderRadius": "8px",
                            "padding": "14px", "minWidth": "300px", "color": MUTED}),
            html.Div(id="flowbox", style={"flex": "1 1 300px", "backgroundColor": PANEL, "borderRadius": "8px",
                                          "padding": "14px", "minWidth": "280px"}),
            html.Div(id="log", style={"flex": "1 1 380px", "backgroundColor": PANEL, "borderRadius": "8px",
                                      "padding": "14px", "maxHeight": "230px", "overflowY": "auto", "minWidth": "300px",
                                      "fontSize": "12px"}),
        ]),
        dcc.Checklist(id="layers", options=[{"label": " " + lab, "value": v} for v, lab in LAYER_OPTIONS],
                      value=[v for v, _ in LAYER_OPTIONS], inline=True,
                      labelStyle={"marginRight": "16px", "color": MUTED}, style={"margin": "10px 0"}),
        dcc.Graph(id="graph", config={"displaylogo": False, "scrollZoom": True}),
        dcc.Interval(id="tick", interval=config.REFRESH_MS, n_intervals=0),
    ])


def _fmt(p):
    return f"{p:,.1f}"


def _hhmm(ts):
    return datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%H:%M:%S")


def render_signal(view):
    rows = []
    if view["mode"] == "ACTIVE":
        tr = view["trade"]
        color = GREEN if tr["dir"] == 1 else RED
        rows.append(html.Div(view["headline"], style={"fontSize": "22px", "fontWeight": "700", "color": color}))
        rows.append(html.Div(f"Confidence {tr['confidence']:.0f}% | trigger: {tr['sweep']} | bars held {view['held']}",
                             style={"color": MUTED, "marginBottom": "6px"}))
        for lab, val in (("Entry", tr["entry"]), ("Stop", tr["sl"]), ("TP1", tr["tp1"]), ("TP2 (runner)", tr["tp2"])):
            rows.append(html.Div(f"{lab}: {_fmt(val)}"))
        rows.append(html.Div(f"Target type: {tr['target_type']} | R:R {tr['rr']:.2f}"))
        rows.append(html.Div(f"Open P/L: {view['pnl_r']:+.2f}R",
                             style={"fontWeight": "700", "color": GREEN if view["pnl_r"] >= 0 else RED, "marginTop": "6px"}))
        for n_ in view["notes"]:
            rows.append(html.Div("• " + n_, style={"color": AMBER}))
    else:
        sig = view["sig"]
        d = sig["dir"]
        side = "LONG" if d == 1 else "SHORT"
        color = {"ENTER": GREEN, "WATCH": AMBER, "AVOID": RED}.get(sig["status"], MUTED)
        rows.append(html.Div(f"{sig['status']}" + (f" ({side} bias)" if sig["status"] != "NO SETUP" else ""),
                             style={"fontSize": "22px", "fontWeight": "700", "color": color}))
        rows.append(html.Div(f"Confidence {sig['confidence']:.0f}%", style={"color": MUTED, "marginBottom": "6px"}))
        for k, v in sig["checks"].items():
            rows.append(html.Div(("✓ " if v else "✗ ") + k.replace("_", " ").title(),
                                 style={"color": GREEN if v else MUTED}))
        if sig["reason"]:
            rows.append(html.Div(sig["reason"], style={"color": AMBER, "marginTop": "6px"}))
        if sig["plan"]:
            pl = sig["plan"]
            rows.append(html.Div(f"Plan if valid: entry {_fmt(pl['entry'])} | SL {_fmt(pl['sl'])} | TP {_fmt(pl['tp1'])} | R:R {pl['rr']:.2f}",
                                 style={"color": MUTED, "marginTop": "6px"}))
    return rows


def render_flow(ctx, lf, dstate):
    df = ctx["df"]
    t = ctx["n"] - 1
    sm = float(df["sm_score"].values[t])
    blended = 0.6 * sm + 0.4 * lf["score"]
    label = "INSTITUTIONS BUYING" if blended >= 25 else "INSTITUTIONS SELLING" if blended <= -25 else "NO CLEAR INSTITUTIONAL FLOW"
    color = GREEN if blended >= 25 else RED if blended <= -25 else MUTED
    rows = [html.Div(label, style={"fontSize": "18px", "fontWeight": "700", "color": color}),
            html.Div(f"Blended flow score {blended:+.0f} (candle {sm:+.0f} / live {lf['score']:+.0f})", style={"color": MUTED}),
            html.Div(f"Structure state: {ctx['gib_state']}"),
            html.Div(f"Imbalance pressure: {df['pressure'].values[t]:+.0f}"),
            html.Div(f"Last whale footprint: score {df['whale_score'].values[t]:.0f}, dir {int(df['whale_dir'].values[t]):+d}"),
            html.Div(f"Tape imbalance: {lf['tape'] * 100:+.0f}% | Depth imbalance: {lf['depth_imb'] * 100:+.0f}%"),
            html.Div(f"Hidden-order (iceberg) bias: {lf['iceberg']:+d}")]
    if dstate:
        rows.append(html.Div(f"Book ±{config.DEPTH_BAND_PCT}%: bids ${dstate['snap']['bid_usd'] / 1e6:.1f}M / asks ${dstate['snap']['ask_usd'] / 1e6:.1f}M",
                             style={"color": MUTED}))
    return rows


def render_log(ctx, raw, dstate):
    rows = []
    items = []
    for e in ctx["traps"]["events"] + ctx["flow"]["ignitions"]:
        items.append((e["idx"], e))
    items.sort(key=lambda x: -x[0])
    times = raw["time"]
    for idx, e in items[:10]:
        col = GREEN if e["dir"] == 1 else RED
        rows.append(html.Div(f"{times.iloc[idx].strftime('%m-%d %H:%M')}  {e['type']}  @ {e['level']:,.0f}  ({e['strength']:.0f})",
                             style={"color": col}))
    if dstate:
        rows.append(html.Hr(style={"borderColor": "#30363d"}))
        for e in reversed(dstate["events"][-8:]):
            col = GREEN if e["bias"] == 1 else RED if e["bias"] == -1 else MUTED
            rows.append(html.Div(f"{_hhmm(e['ts'])}  {e['text']}", style={"color": col}))
    return rows or [html.Div("No events yet.", style={"color": MUTED})]


def get_live():
    """One shared snapshot for all viewers, refreshed at most every SNAPSHOT_TTL seconds."""
    now = time.time()
    if STATE["live"] is not None and now - STATE["live_ts"] < config.SNAPSHOT_TTL:
        return STATE["live"]
    if STATE["fail"] and now - STATE["fail_ts"] < 4.0:
        raise RuntimeError(STATE["fail"])
    try:
        snap = feed.snapshot()
    except Exception as e:
        STATE["fail"], STATE["fail_ts"] = str(e), time.time()
        raise
    STATE["fail"] = None
    raw = snap["klines"]
    key = int(raw["open_time"].iloc[-2])
    if STATE["key"] != key or STATE["ctx"] is None or STATE["ctx"]["n"] != len(raw) - 1:
        STATE["ctx"] = pipeline.build_context(raw)
        STATE["key"] = key
    ctx = STATE["ctx"]
    dstate = STATE["tracker"].update(snap["depth"], snap["trades"]) if snap["depth"] is not None else None
    lf = flow.live_flow(dstate, snap["trades"])
    STATE["live"] = {"snap": snap, "raw": raw, "ctx": ctx, "dstate": dstate, "lf": lf}
    STATE["live_ts"] = now
    return STATE["live"]


@app.callback(Output("graph", "figure"), Output("signal", "children"), Output("flowbox", "children"),
              Output("log", "children"), Output("header", "children"),
              Input("tick", "n_intervals"), Input("layers", "value"))
def refresh(_n, layers):
    with STATE["lock"]:
        try:
            live = get_live()
            snap, raw, ctx, dstate, lf = live["snap"], live["raw"], live["ctx"], live["dstate"], live["lf"]
            view = decision.live_view(ctx, raw.iloc[-1], snap["price"], lf)
            fig = chart.build_figure(ctx, raw, dstate, layers)
            nxt = int(raw["open_time"].iloc[-1] / 1000) + config.INTERVAL_SEC - int(time.time())
            nxt = max(nxt, 0)
            header = [html.Span(f"{config.SYMBOL} {config.INTERVAL}", style={"fontSize": "20px", "fontWeight": "700"}),
                      html.Span(f"{snap['price']:,.2f}", style={"fontSize": "20px", "color": AMBER}),
                      html.Span(f"next 15m close in {nxt // 60:02d}:{nxt % 60:02d}", style={"color": MUTED}),
                      html.Span(f"feed: {snap['endpoint']}", style={"color": MUTED}),
                      html.Span(" | ".join(snap["errors"]), style={"color": RED})]
            return fig, render_signal(view), render_flow(ctx, lf, dstate), render_log(ctx, raw, dstate), header
        except Exception as e:
            msg = f"Error: {e}"
            box = [html.Div(msg, style={"color": RED, "fontWeight": "700"}),
                   html.Div("Open /diag on this site to test the Binance connection.", style={"color": MUTED})]
            return no_update, box, no_update, no_update, [html.Span(msg, style={"color": RED})]


if __name__ == "__main__":
    app.run(host=config.HOST, port=config.PORT, debug=False)

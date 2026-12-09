"""
Streamlit / Plotly layer for the forecast simulator (see forecast.py).

    res, msg = compute_forecast(data, score_result, gold_bias_result, fcfg)
    fc_end   = draw_forecast(fig, res, fcfg, tail)         # fan + simulated candles on the Gold chart
    add_now_marker(fig, last_ts)                           # dotted "last bar" line
    render_forecast_panel(res, msg, lv, fcfg, data, signal)
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

try:
    from .forecast import (run_forecast, quantile_paths, pick_path, summary, touch_probs,
                           plan_outcomes, walk_forward)
    from .bias import _bar_minutes
except ImportError:
    from forecast import (run_forecast, quantile_paths, pick_path, summary, touch_probs,
                          plan_outcomes, walk_forward)
    from bias import _bar_minutes

_GREEN, _RED, _BLUE, _GREY = "#2E8B57", "#B22222", "#4B6EAF", "#888888"
_SCN_LABEL = {"median": "median-like path", "bull": "bullish-case path (≈75th pct)",
              "bear": "bearish-case path (≈25th pct)"}


# -----------------------------------------------------------------------------
# computation
# -----------------------------------------------------------------------------
def signal_for(fcfg, score_result, gold_bias_result):
    if fcfg.signal == "composite":
        return score_result.composite
    if fcfg.signal == "bias" and gold_bias_result is not None:
        return gold_bias_result.frame["bias"]
    return None


def compute_forecast(data, score_result, gold_bias_result, fcfg):
    """Never raises: returns (ForecastResult | None, message)."""
    gdf = data.get("gold")
    if gdf is None or len(gdf) == 0:
        return None, "no Gold data"
    try:
        return run_forecast(gdf, signal_for(fcfg, score_result, gold_bias_result), fcfg)
    except Exception as e:                                   # pragma: no cover - defensive
        return None, f"{type(e).__name__}: {e}"


# -----------------------------------------------------------------------------
# chart
# -----------------------------------------------------------------------------
def add_now_marker(fig, last_ts) -> None:
    fig.add_shape(type="line", xref="x", yref="paper", x0=last_ts, x1=last_ts, y0=0, y1=1,
                  line=dict(color="#777", width=1, dash="dot"))
    fig.add_annotation(x=last_ts, y=1.0, yref="paper", xanchor="right", yanchor="bottom",
                       showarrow=False, text=f"last bar {last_ts:%d %b %H:%M}",
                       font=dict(size=9, color="#777"))


def hidden_slots(observed: pd.DatetimeIndex, first, last, bar_min: float) -> pd.DatetimeIndex:
    """Bar slots between `first` and `last` where no bar (real or simulated) exists:
    weekends, the daily maintenance break, holidays."""
    step = pd.Timedelta(minutes=bar_min)
    grid = pd.date_range(first, last, freq=step)
    return grid.difference(pd.DatetimeIndex(observed))


def apply_gap_breaks(fig, tail_index: pd.DatetimeIndex, fc_ts=None) -> None:
    """Hide closed periods on the x-axis (TradingView-style) so candles are contiguous and the
    simulated candles sit right next to the last real bar even over a weekend."""
    bar_min = _bar_minutes(tail_index)
    if bar_min >= 600:                                   # daily bars: just hide Saturdays/Sundays
        fig.update_xaxes(rangebreaks=[dict(bounds=["sat", "mon"])])
        return
    obs = tail_index if fc_ts is None else tail_index.append(pd.DatetimeIndex(fc_ts))
    last = obs.max()
    miss = hidden_slots(obs, tail_index[0], last, bar_min)
    if 0 < len(miss) <= 8000:
        fig.update_xaxes(rangebreaks=[dict(
            values=list(miss.strftime("%Y-%m-%d %H:%M:%S")), dvalue=int(bar_min * 60 * 1000))])


def draw_forecast(fig, res, fcfg, tail: pd.DataFrame, extend_axis: bool = True):
    """Fan (5–95 / 25–75), median line and scenario candles. Returns the last future timestamp."""
    xs = [res.last_ts] + list(res.ts)
    q = quantile_paths(res)
    lc = res.last_close

    def band(lo, hi, rgba, name):
        fig.add_trace(go.Scatter(
            x=xs + xs[::-1], y=[lc] + list(hi) + [lc] + list(lo)[::-1],
            fill="toself", fillcolor=rgba, line=dict(width=0), hoverinfo="skip", name=name,
            showlegend=True))

    if fcfg.show_fan:
        band(q[5], q[95], "rgba(75,110,175,0.10)", "90% range")
        band(q[25], q[75], "rgba(75,110,175,0.20)", "50% range")
        fig.add_trace(go.Scatter(x=xs, y=[lc] + list(q[50]), mode="lines", name="median",
                                 line=dict(color=_BLUE, width=1.4, dash="dash")))

    idx = pick_path(res, fcfg.scenario)
    if idx is not None:
        fig.add_trace(go.Candlestick(
            x=res.ts, open=res.O[idx], high=res.H[idx], low=res.L[idx], close=res.C[idx],
            name=f"SIMULATED · {_SCN_LABEL.get(fcfg.scenario, fcfg.scenario)}",
            increasing=dict(line=dict(color=_GREEN, width=1.2), fillcolor="rgba(46,139,87,0.30)"),
            decreasing=dict(line=dict(color=_RED, width=1.2), fillcolor="rgba(178,34,34,0.30)"),
            opacity=0.95))
        top = float(res.H[idx].max())
        fig.add_annotation(x=res.ts[len(res.ts) // 2], y=top, yanchor="bottom", showarrow=False,
                           text="SIMULATED — one possible path, not a prediction",
                           font=dict(size=9, color=_BLUE))
    end = res.ts[-1]
    if extend_axis:
        span = tail.index[-1] - tail.index[0]
        fig.update_xaxes(range=[tail.index[0], end + span * 0.05])
    return end


# -----------------------------------------------------------------------------
# panel
# -----------------------------------------------------------------------------
def _fmt_money(v: float) -> str:
    return f"{v:+,.2f}"


def _verdict_cov(c90: float, se: float) -> str:
    if c90 < 0.90 - 2 * se - 0.03:
        return "⚠ cone too NARROW (outcomes escape it too often)"
    if c90 > 0.90 + 2 * se + 0.05:
        return "cone a bit too wide (conservative)"
    return "well calibrated"


def _render_report(df, signal, fcfg, res) -> None:
    key = (str(res.last_ts), res.ts.shape[0], fcfg.signal, fcfg.tilt, fcfg.n_paths)
    with st.expander("Report card: how well would this simulator have done on your own data?", expanded=False):
        st.caption("Replays the simulator from many past points (each using ONLY data available then) and scores "
                   "the outcome. Takes ~10–40 seconds.")
        if st.button("Run walk-forward check", key="fc_report_btn"):
            with st.spinner("Replaying past forecasts…"):
                try:
                    rep, summ = walk_forward(df, signal, fcfg, n_paths=300, max_origins=60,
                                             horizon=res.ts.shape[0])
                    st.session_state["fc_report"] = (key, rep, summ)
                except Exception as e:
                    st.session_state["fc_report"] = (key, None, {"error": f"{type(e).__name__}: {e}"})
        got = st.session_state.get("fc_report")
        if not got or got[0] != key:
            return
        _, rep, s = got
        if rep is None or s.get("n_origins", 0) == 0:
            st.warning(s.get("error", "Not enough history for a walk-forward check."))
            return
        n = int(s["n_origins"])
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("50% range held", f"{s['coverage50']:.0%}", help="Ideal: 50%")
        c2.metric("90% range held", f"{s['coverage90']:.0%}", help="Ideal: 90%")
        c3.metric("Direction hit-rate",
                  "—" if np.isnan(s["dir_hit_rate"]) else f"{s['dir_hit_rate']:.0%}",
                  help=f"Median forecast direction vs outcome (n={s['dir_n']}). 50% = coin flip.")
        c4.metric("Windows tested", f"{n}", help=f"Non-overlapping {int(s['horizon'])}-bar windows")
        st.markdown(
            f"- **Calibration:** {_verdict_cov(s['coverage90'], s['se_coverage90'])}. "
            f"(±{100 * 2 * s['se_coverage90']:.0f} pp is just sampling noise at n={n}.)\n"
            f"- **Beats a plain random-walk cone:** {s['skill_vs_naive']:+.1%} "
            f"(t = {s['skill_vs_naive_t']:.1f}).\n"
            f"- **Does the system's drift help?** {s['skill_vs_nodrift']:+.1%} versus the same forecast "
            f"with no drift (t = {s['skill_vs_nodrift_t']:.1f}); drift was switched on in "
            f"{s['drift_active_share']:.0%} of windows.")
        if abs(s["skill_vs_nodrift_t"]) < 2:
            st.info("The drift's contribution is not statistically distinguishable from zero on this much data, "
                    "so treat the direction of the median path as weak evidence. The cone width and zone/plan "
                    "probabilities do not depend on it.")
        pit = rep["pit"].to_numpy()
        h, _ = np.histogram(pit, bins=10, range=(0, 1))
        fig = go.Figure(go.Bar(x=[f"{i / 10:.1f}" for i in range(10)], y=h, marker_color=_BLUE))
        fig.add_hline(y=len(pit) / 10, line_dash="dot", line_color=_GREY)
        fig.update_layout(height=200, margin=dict(l=10, r=10, t=24, b=10), title=dict(
            text="Where outcomes landed inside the forecast (flat = calibrated; U-shape = too narrow; hump = too wide)",
            font=dict(size=11)))
        st.plotly_chart(fig, use_container_width=True)
        if n < 40:
            st.caption("⚠ Few windows: yfinance intraday history is short. Conclusions are tentative.")


def render_forecast_panel(res, msg, lv, fcfg, data, signal) -> None:
    st.subheader("🔮 Forecast simulator")
    if res is None:
        st.info(f"Forecast unavailable: {msg}")
        return
    H = res.ts.shape[0]
    hours = (res.ts[-1] - res.last_ts).total_seconds() / 3600.0
    s = summary(res)
    e = res.edge
    st.caption(
        f"{res.cfg.n_paths:,} simulated paths · {H} bars ahead (≈ {hours:.1f} h of clock time, following the "
        f"trading schedule in your data) · candles drawn: **{_SCN_LABEL.get(fcfg.scenario, 'none')}** · "
        f"method: your own historical candle shapes, rescaled by time-of-day volatility (NY session is "
        f"simulated hotter than Asia) with volatility clustering. Same data → same forecast (seed {res.seed}).")

    a, b, c, d = st.columns(4)
    a.metric("Chance higher at horizon", f"{s['p_up']:.0%}", delta=f"±{100 * s['p_up_mc_err']:.0f} pp sim. error",
             delta_color="off")
    b.metric("Median move", _fmt_money(s["median_move"]), delta=f"{s['median_move_pct']:+.2f}%", delta_color="off")
    c.metric("80% of paths end between", f"{s['lo80']:,.0f} – {s['hi80']:,.0f}")
    d.metric("Typical range (median high / low)", f"{s['exp_high']:,.0f} / {s['exp_low']:,.0f}")

    # ---- what the system's opinion contributes ----------------------------------
    if e.signal == "none" or fcfg.tilt == 0:
        st.markdown("**Drift:** none (driftless forecast): symmetric cone around the current price.")
    else:
        drift_usd = res.last_close * (np.exp(e.drift_total) - 1)
        hit = "" if e.hit_rate is None else f" · when |signal| ≥ 20 it pointed the right way {e.hit_rate:.0%} of the time"
        st.markdown(
            f"**Drift from {e.signal}:** {_fmt_money(drift_usd)} over the horizon "
            f"(signal now {100 * e.x_now:+.0f}; fitted slope β={e.beta:.2f}, t={e.t:.1f}, "
            f"weight {e.weight:.0%}{hit}).  \n_{e.note}._")

    # ---- plan probabilities ---------------------------------------------------------
    if lv is not None:
        po = plan_outcomes(res, lv.plan)
        if po is not None:
            side = lv.plan["side"]
            st.markdown(f"**Execution plan played through all {res.cfg.n_paths:,} paths** "
                        f"({side} · entry {lv.plan['entry']:,.2f} · stop {lv.plan['stop']:,.2f} · "
                        f"T1 {lv.plan['t1'][0]:,.2f}):")
            p1, p2, p3, p4, p5 = st.columns(5)
            p1.metric("Entry fills", f"{po['p_fill']:.0%}")
            p2.metric("T1 before stop", f"{po['p_t1_given_fill']:.0%}", help="Among fills")
            p3.metric("Stopped out", f"{po['p_stop_given_fill']:.0%}", help="Among fills. Stop wins if both in one bar.")
            p4.metric("Still open at end", f"{po['p_timeout'] / max(po['p_fill'], 1e-9):.0%}", help="Among fills")
            p5.metric("Expected R", f"{po['exp_R_given_fill']:+.2f}", help="Average R per filled trade, simulated")
            st.caption("Model-based, before spread and slippage. These odds describe the simulated world built from "
                       "your recent data; they are not a guarantee.")
        if len(lv.zones):
            tp = touch_probs(res, lv.zones)
            if len(tp):
                tp = tp.assign(
                    Zone=lambda d_: d_["lo"].map("{:,.2f}".format) + " – " + d_["hi"].map("{:,.2f}".format),
                    **{"Chance of touch": lambda d_: d_["p_touch"].map("{:.0%}".format),
                       "Median bars to touch": lambda d_: d_["median_bars"].map(
                           lambda v: "—" if pd.isna(v) else f"{v:.0f}")})
                tp = tp.rename(columns={"role": "Role", "sources": "Sources"}).sort_values("price", ascending=False)
                st.markdown("**Chance price trades into each zone within the horizon**")
                st.dataframe(tp[["Role", "Zone", "Chance of touch", "Median bars to touch", "Sources"]]
                             .set_index("Role"), use_container_width=True)

    _render_report(data.get("gold"), signal, fcfg, res)
    st.caption("A scenario generator, not a prediction of any single candle. Real markets gap, change regime and "
               "react to news that no sample of past candles contains.")

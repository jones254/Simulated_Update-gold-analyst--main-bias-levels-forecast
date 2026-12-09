"""
Configuration container for the Gold Scalper engine.

Multi-market macro model for **Gold (GC=F / XAU/USD)** using 7 correlated
markets as inputs:

    DXY          - US Dollar Index (negatively correlated with gold)
    IEF          - 7-10y US Treasuries (yield/risk proxy)
    Silver       - sister precious metal (positively correlated)
    SP500        - equities (risk-on/off)
    EUR/USD      - dollar strength cross-check
    VIX          - volatility / fear
    Gold         - the TARGET instrument
"""

from __future__ import annotations
from dataclasses import dataclass, field, asdict
from typing import Dict

try:
    from .bias import BiasConfig, MODES as BIAS_MODES
    from .levels import LevelsConfig
    from .forecast import ForecastConfig
except ImportError:
    from bias import BiasConfig, MODES as BIAS_MODES
    from levels import LevelsConfig
    from forecast import ForecastConfig


# -----------------------------------------------------------------------------
# Default constants
# -----------------------------------------------------------------------------
DEFAULT_DATA_SOURCE = "yfinance"   # "yfinance" or "twelvedata"
DEFAULT_TWELVE_DATA_KEY = ""       # populate via env var or sidebar

DEFAULT_WEIGHTS: Dict[str, float] = {
    "dxy":    25.0,
    "ief":    20.0,
    "silver": 15.0,
    "sp500":  15.0,
    "eurusd": 10.0,
    "vix":    10.0,
    "gold":    5.0,
}

DEFAULT_PERIODS = {
    "ema_fast": 20,
    "ema_slow": 50,
    "rsi_len":  14,
    "roc_len":  20,
}

DEFAULT_FORECASTS = {
    "short":  {"ema_fast": 10, "ema_slow": 20,  "rsi": 7},
    "medium": {"ema_fast": 20, "ema_slow": 50,  "rsi": 14},
    "long":   {"ema_fast": 50, "ema_slow": 200, "rsi": 21},
}

MARKET_LABELS = {
    "dxy":    "DXY",
    "ief":    "US Treasuries (IEF)",
    "silver": "Silver",
    "sp500":  "S&P 500",
    "eurusd": "EUR/USD",
    "vix":    "VIX",
    "gold":   "Gold",
}

# Only DXY has a clean negative correlation with gold.
# (IEF reflects yields which are *inverted* in price; silver / SP500 /
# EUR/USD / VIX all have a positive sign relationship with gold direction
# in this model.)
NEGATIVE_CORRELATIONS = {"dxy"}


# -----------------------------------------------------------------------------
# Config dataclass
# -----------------------------------------------------------------------------
@dataclass
class Config:
    data_source: str = DEFAULT_DATA_SOURCE
    twelvedata_api_key: str = DEFAULT_TWELVE_DATA_KEY
    interval: str = "1d"   # 1m, 5m, 15m, 30m, 1h, 1d
    weights: Dict[str, float] = field(default_factory=lambda: dict(DEFAULT_WEIGHTS))
    periods: Dict[str, int]  = field(default_factory=lambda: dict(DEFAULT_PERIODS))
    forecasts: Dict[str, Dict[str, int]] = field(default_factory=lambda: {
        k: dict(v) for k, v in DEFAULT_FORECASTS.items()
    })
    # Direction-bias engine (daily VWAP + market structure + SuperTrend/ADX)
    bias: BiasConfig = field(default_factory=BiasConfig)
    # Execution levels (auto-plotted zones + entry/stop/target plan)
    levels: LevelsConfig = field(default_factory=LevelsConfig)
    # Forecast simulator (simulated candles + probability fan on the Gold chart)
    forecast: ForecastConfig = field(default_factory=ForecastConfig)

    # --- helpers -------------------------------------------------------------
    def weight_sum(self) -> float:
        return sum(max(0.0, v) for v in self.weights.values()) or 1.0

    def normalized_weights(self) -> Dict[str, float]:
        s = self.weight_sum()
        return {k: max(0.0, v) / s for k, v in self.weights.items()}

    def as_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_sidebar(cls) -> "Config":
        """Build a Config from the Streamlit sidebar (lazy import)."""
        import streamlit as st
        cfg = cls()

        with st.sidebar:
            st.subheader("Data Source")
            src = st.selectbox(
                "Provider",
                ["yfinance", "twelvedata"],
                index=0 if cfg.data_source == "yfinance" else 1,
                help=(
                    "yfinance is free, no key, covers all 7 markets.  "
                    "Twelve Data needs a free API key from twelvedata.com."
                ),
            )
            cfg.data_source = src
            if src == "twelvedata":
                cfg.twelvedata_api_key = st.text_input(
                    "Twelve Data API key", value=cfg.twelvedata_api_key, type="password"
                )

            # Data interval
            try:
                from .data import INTERVAL_CONFIG
            except ImportError:
                from data import INTERVAL_CONFIG
            interval_opts = list(INTERVAL_CONFIG.keys())
            current_idx = interval_opts.index(cfg.interval) if cfg.interval in interval_opts else 0
            cfg.interval = st.selectbox(
                "Data interval (bar size)",
                interval_opts,
                index=current_idx,
                help=(
                    "1d = swing trading (years of history).  "
                    "1h = intraday (60-day lookback).  "
                    "15m/5m/1m = scalping (7-30 day lookback)."
                ),
                key="interval_select",
            )
            cfg._interval_lookback = INTERVAL_CONFIG[cfg.interval]["lookback_days"]

            # Weights
            st.subheader("Weights (% — auto-normalized)")
            new_w = {}
            for k, label in MARKET_LABELS.items():
                new_w[k] = st.slider(
                    label, 0, 100, int(cfg.weights.get(k, 0)), step=1, key=f"w_{k}"
                )
            cfg.weights = new_w

            # Direction bias (feeds every market's asset score + Gold gate)
            with st.expander("Direction bias (VWAP + Structure + Trend)", expanded=False):
                b = cfg.bias
                b.enabled = st.checkbox(
                    "Use direction bias in composite", value=b.enabled, key="bias_on",
                    help="Off = original EMA/RSI/ROC scoring only (use for A/B backtests).")
                mode_labels = {
                    "hybrid":    "Hybrid — VWAP + Structure + Trend",
                    "structure": "A — VWAP + Market Structure (MTF)",
                    "trend":     "B — VWAP + SuperTrend / ADX",
                }
                b.mode = st.selectbox(
                    "Bias model", list(mode_labels.keys()),
                    index=list(mode_labels.keys()).index(b.mode),
                    format_func=lambda k: mode_labels[k], key="bias_mode")
                b.blend = st.slider(
                    "Bias share of each market's score", 0.0, 1.0, float(b.blend), 0.05,
                    key="bias_blend",
                    help="0 = legacy score only, 1 = bias only.")
                b.gold_gate = st.slider(
                    "Gold gate (damp composite when Gold's bias disagrees)",
                    0.0, 0.8, float(b.gold_gate), 0.05, key="bias_gate")
                b.vwap_window = st.number_input(
                    "VWAP window (daily bars)", 5, 120, int(b.vwap_window), key="bias_vwapwin",
                    help="Intraday data uses a session VWAP that resets each day.")
                b.swing_len = st.number_input(
                    "Swing strength (daily / HTF)", 2, 10, int(b.swing_len), key="bias_swing")
                b.swing_len_intraday = st.number_input(
                    "Swing strength (intraday)", 2, 15, int(b.swing_len_intraday), key="bias_swing_i")
                b.st_period = st.number_input("SuperTrend ATR length", 3, 50, int(b.st_period), key="bias_stp")
                b.st_mult = st.number_input("SuperTrend multiplier", 1.0, 6.0, float(b.st_mult), 0.5, key="bias_stm")
                b.adx_len = st.number_input("ADX length", 5, 50, int(b.adx_len), key="bias_adx")

            # Execution levels (zones drawn on the Gold chart)
            with st.expander("Execution levels (auto zones)", expanded=False):
                lc = cfg.levels
                lc.enabled = st.checkbox("Plot execution levels on the chart", value=lc.enabled, key="lv_on")
                lc.top_n = st.number_input("Max zones shown", 3, 20, int(lc.top_n), key="lv_topn")
                lc.min_score = st.number_input(
                    "Min zone score to show", 1.0, 8.0, float(lc.min_score), 0.5, key="lv_minscore",
                    help="Confluence score: independent source groups (VWAP, session, structure, volume, "
                         "round) count fully; extra levels in the same group add 25%.")
                lc.min_entry_score = st.number_input(
                    "Min score for an ENTRY zone", 1.0, 10.0, float(lc.min_entry_score), 0.5, key="lv_minentry")
                lc.min_rr = st.number_input("Min R:R for the first target", 1.0, 5.0, float(lc.min_rr), 0.25, key="lv_minrr")
                lc.ny_or_start = st.text_input(
                    "NY opening range start (NY time, HH:MM)", lc.ny_or_start, key="lv_orstart",
                    help="Assumes the data timestamps are New York wall-clock time.")
                lc.ny_or_minutes = st.number_input("Opening range length (min)", 5, 120, int(lc.ny_or_minutes), 5, key="lv_ormin")
                lc.round_step = st.number_input("Round-number grid ($, 0 = off)", 0.0, 500.0, float(lc.round_step), 5.0, key="lv_round")

            # Forecast simulator
            with st.expander("Forecast simulator", expanded=False):
                fc = cfg.forecast
                fc.enabled = st.checkbox("Show forecast simulator on the chart", value=fc.enabled, key="fc_on")
                scn = {"median": "Median-like path", "bull": "Bullish-case path (~75th pct)",
                       "bear": "Bearish-case path (~25th pct)", "none": "Fan only (no candles)"}
                fc.scenario = st.selectbox("Simulated candles show", list(scn.keys()),
                                           index=list(scn.keys()).index(fc.scenario),
                                           format_func=lambda k: scn[k], key="fc_scn")
                fc.show_fan = st.checkbox("Probability fan (50% / 90% range)", value=fc.show_fan, key="fc_fan")
                fc.horizon = st.number_input(
                    "Bars ahead (0 = auto, ~8 trading hours)", 0, 200, int(fc.horizon), key="fc_h")
                fc.n_paths = st.select_slider("Simulated paths", options=[200, 500, 1000, 2000, 3000, 5000],
                                              value=int(fc.n_paths) if int(fc.n_paths) in (200, 500, 1000, 2000, 3000, 5000) else 1000,
                                              key="fc_n")
                sigs = {"composite": "7-market composite", "bias": "Gold direction bias", "none": "None (driftless)"}
                fc.signal = st.selectbox("Direction comes from", list(sigs.keys()),
                                         index=list(sigs.keys()).index(fc.signal),
                                         format_func=lambda k: sigs[k], key="fc_sig",
                                         help="The drift is fitted to YOUR data and only applied if statistically "
                                              "supported; otherwise the forecast is a symmetric cone.")
                fc.tilt = st.slider("Drift strength", 0.0, 2.0, float(fc.tilt), 0.1, key="fc_tilt",
                                    help="0 = ignore the signal, 1 = as fitted, 2 = double (not recommended).")
                fc.block_len = st.number_input("Candle block length (bars)", 1, 24, int(fc.block_len), key="fc_blk")
                fc.seed = (int(st.number_input("Random seed (0 = automatic)", 0, 2**31 - 1, int(fc.seed or 0), key="fc_seed")) or None)

            # Indicator periods
            with st.expander("Indicator periods", expanded=False):
                cfg.periods["ema_fast"] = st.number_input(
                    "EMA fast", 2, 200, cfg.periods["ema_fast"])
                cfg.periods["ema_slow"] = st.number_input(
                    "EMA slow", 5, 400, cfg.periods["ema_slow"])
                cfg.periods["rsi_len"]  = st.number_input(
                    "RSI length", 2, 100, cfg.periods["rsi_len"])
                cfg.periods["roc_len"]  = st.number_input(
                    "ROC length", 1, 200, cfg.periods["roc_len"])

            # Forecast horizons
            with st.expander("Forecast horizons", expanded=False):
                st.caption("Short (15-30m)")
                cfg.forecasts["short"]["ema_fast"]  = st.number_input("S EMA fast", 2, 50, cfg.forecasts["short"]["ema_fast"])
                cfg.forecasts["short"]["ema_slow"]  = st.number_input("S EMA slow", 5, 100, cfg.forecasts["short"]["ema_slow"])
                cfg.forecasts["short"]["rsi"]       = st.number_input("S RSI",      2, 50,  cfg.forecasts["short"]["rsi"])
                st.caption("Medium (1-4h)")
                cfg.forecasts["medium"]["ema_fast"] = st.number_input("M EMA fast", 2, 100, cfg.forecasts["medium"]["ema_fast"])
                cfg.forecasts["medium"]["ema_slow"] = st.number_input("M EMA slow", 5, 200, cfg.forecasts["medium"]["ema_slow"])
                cfg.forecasts["medium"]["rsi"]      = st.number_input("M RSI",      2, 50,  cfg.forecasts["medium"]["rsi"])
                st.caption("Long (1-3d)")
                cfg.forecasts["long"]["ema_fast"]   = st.number_input("L EMA fast", 5, 200, cfg.forecasts["long"]["ema_fast"])
                cfg.forecasts["long"]["ema_slow"]   = st.number_input("L EMA slow", 10, 400, cfg.forecasts["long"]["ema_slow"])
                cfg.forecasts["long"]["rsi"]        = st.number_input("L RSI",      2, 100, cfg.forecasts["long"]["rsi"])

            if st.button("Reset to defaults"):
                st.rerun()

        return cfg

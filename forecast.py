"""
Forecast simulator for the Gold Scalper.

Simulates thousands of possible futures (OHLC candles) from the data on hand and
summarises them as a probability fan, one representative candle path, and
actionable probabilities (zone touches, plan outcome).

METHOD  -  filtered historical simulation (FHS) with block bootstrap
-------------------------------------------------------------------
 1. Returns are de-seasonalised: each time-of-day bucket gets a volatility
    factor f(b)  (so the New York session is simulated as more volatile than
    Asia, because in your data it IS).
 2. Conditional volatility sigma_t is an EWMA of de-seasonalised squared returns.
 3. Every historical bar is standardised into a candle SHAPE
        (open, high, low, close) relative to the previous close, in units of
        sigma_{t-1} * f(b_t).   The library is demeaned (no built-in trend) and
        scaled to unit std.
 4. A simulated path draws blocks of consecutive library shapes (keeps wicks,
    gaps, short-term dependence), preferring blocks that start at a similar
    time of day, and rescales them by a simulated sigma that follows a
    GARCH(1,1)-style recursion (volatility clustering + mean reversion) with
    a per-path volatility multiplier (honest uncertainty in the cone width).
 5. DRIFT is the only place the system's opinion enters.  It is estimated from
    the data on hand: regress the next-H-bar standardised return on the chosen
    signal (composite / bias).  The slope is applied only if it is positive and
    statistically supported (t > 1, full weight at t >= 3), otherwise drift is 0.
    So if your signal has no measurable edge in this sample, the simulator
    says so and forecasts a symmetric cone instead of inventing a direction.

Everything is causal: a forecast at bar t uses only data up to t.
A walk-forward report (`walk_forward`) measures calibration (does the 90% cone
contain the outcome ~90% of the time?) and skill versus drift-free and naive
baselines on the data on hand.

This is a statistical scenario generator, not a prediction of any one candle.
"""

from __future__ import annotations
from dataclasses import dataclass, field, replace
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

try:
    from .bias import _prepare, _bar_minutes
except ImportError:
    from bias import _prepare, _bar_minutes

QUANTILES = (5, 25, 50, 75, 95)


# -----------------------------------------------------------------------------
# configuration / containers
# -----------------------------------------------------------------------------
@dataclass
class ForecastConfig:
    enabled: bool = True
    horizon: int = 0                 # bars ahead; 0 = auto (~8 trading hours, 10 bars on daily)
    n_paths: int = 1000
    block_len: int = 6               # bootstrap block length (bars)
    tod_match: int = 2               # block start must be within +/- this many time-of-day buckets
    signal: str = "composite"        # "composite" | "bias" | "none"
    tilt: float = 1.0                # multiplier on the estimated (shrunk) drift; 0 = driftless
    garch_alpha: float = 0.06
    garch_beta: float = 0.92
    vol_uncertainty: bool = True
    vol_unc_scale: float = 0.5       # share of historical vol-of-vol applied as per-path multiplier
    seed: Optional[int] = None       # None => derived from the last bar (stable across reruns)
    scenario: str = "median"         # candles drawn: "median" | "bull" | "bear" | "none"
    show_fan: bool = True
    min_history: int = 300


@dataclass
class EdgeStats:
    signal: str
    beta: float = 0.0
    rho: float = 0.0
    t: float = 0.0
    n_eff: float = 0.0
    weight: float = 0.0
    hit_rate: Optional[float] = None
    x_now: float = 0.0
    drift_total: float = 0.0         # log-return drift actually applied over the horizon
    note: str = ""


@dataclass
class FittedModel:
    last_close: float
    last_ts: pd.Timestamp
    bar_min: float
    intraday: bool
    horizon: int
    nb: int
    f2: np.ndarray                   # seasonal variance factor per bucket
    sigma_last: float                # per-bar std of de-seasonalised returns, now
    sigma_long: float
    tau: float                       # vol-of-vol (log) over the horizon
    zo: np.ndarray
    zh: np.ndarray
    zl: np.ndarray
    zc: np.ndarray
    lib_bucket: np.ndarray
    future_ts: pd.DatetimeIndex
    edge: EdgeStats
    hl: int


@dataclass
class ForecastResult:
    ts: pd.DatetimeIndex
    O: np.ndarray                    # (N, H) price arrays
    H: np.ndarray
    L: np.ndarray
    C: np.ndarray
    last_close: float
    last_ts: pd.Timestamp
    edge: EdgeStats
    sigma_bar_pct: float             # typical 1-bar move now (%), incl. seasonality of the first bar
    sigma_h_pct: float               # 1-sigma move over the horizon (%)
    seed: int
    cfg: ForecastConfig
    notes: List[str] = field(default_factory=list)


# -----------------------------------------------------------------------------
# calendar helpers
# -----------------------------------------------------------------------------
def _bucket(idx: pd.DatetimeIndex, bar_min: float, intraday: bool) -> np.ndarray:
    if not intraday:
        return np.zeros(len(idx), dtype=int)
    return ((idx.hour * 60 + idx.minute) // max(1, int(round(bar_min)))).to_numpy().astype(int)


def _n_buckets(bar_min: float, intraday: bool) -> int:
    return int(np.ceil(1440.0 / max(1, int(round(bar_min))))) if intraday else 1


def _bars_per_day(p: pd.DataFrame, intraday: bool) -> int:
    if not intraday:
        return 1
    cnt = pd.Series(1, index=p.index).groupby(p.index.normalize()).sum().tail(20)
    return int(max(1, cnt.median()))


def auto_horizon(bar_min: float, intraday: bool) -> int:
    if not intraday:
        return 10
    return int(np.clip(round(480.0 / bar_min), 6, 96))


def future_index(p: pd.DataFrame, H: int, bar_min: float, intraday: bool) -> pd.DatetimeIndex:
    """Next H bar timestamps, following the trading schedule observed in the data
    (weekday by weekday), so weekends and the daily maintenance break are skipped."""
    last = p.index[-1]
    step = pd.Timedelta(minutes=bar_min)
    recent = p.index[p.index >= last - pd.Timedelta(days=28)]
    sched: Dict[int, List[int]] = {}
    if intraday:
        dates = recent.normalize()
        mod = (recent.hour * 60 + recent.minute).to_numpy()
        dow = recent.dayofweek.to_numpy()
        df_ = pd.DataFrame({"date": dates, "dow": dow, "mod": mod})
        for d in range(7):
            sub = df_[df_["dow"] == d]
            nd = sub["date"].nunique()
            if nd == 0:
                continue
            need = 1 if nd <= 2 else max(2, int(np.ceil(0.4 * nd)))
            cnt = sub.groupby("mod")["date"].nunique()
            sched[d] = sorted(cnt[cnt >= need].index.tolist())
    else:
        for d in sorted(set(recent.dayofweek)):
            sched[int(d)] = [0]
    out: List[pd.Timestamp] = []
    if sched:
        day0 = last.normalize()
        for k in range(0, 21):
            day = day0 + pd.Timedelta(days=k)
            for m in sched.get(day.dayofweek, []):
                ts = day + pd.Timedelta(minutes=int(m))
                if ts > last:
                    out.append(ts)
            if len(out) >= H:
                break
    if len(out) < H:                                   # fallback: plain steps, skipping weekends
        ts = out[-1] if out else last
        while len(out) < H:
            ts = ts + (step if intraday else pd.Timedelta(days=1))
            if ts.dayofweek < 5 or intraday:
                out.append(ts)
    return pd.DatetimeIndex(out[:H])


# -----------------------------------------------------------------------------
# fitting
# -----------------------------------------------------------------------------
def _winsor(a: np.ndarray, q: float = 0.995) -> np.ndarray:
    v = a[np.isfinite(a)]
    if len(v) == 0:
        return a
    return np.minimum(a, np.quantile(v, q))


def fit_model(df: pd.DataFrame, signal: Optional[pd.Series] = None,
              cfg: Optional[ForecastConfig] = None,
              horizon: Optional[int] = None) -> Tuple[Optional[FittedModel], str]:
    cfg = cfg or ForecastConfig()
    if df is None or len(df) == 0 or "Close" not in df.columns:
        return None, "no price data"
    p = _prepare(df)
    n = len(p)
    if n < cfg.min_history:
        return None, f"need at least {cfg.min_history} bars of history (have {n})"

    bar_min = _bar_minutes(p.index)
    intraday = bar_min < 600.0
    nb = _n_buckets(bar_min, intraday)
    H = int(horizon or cfg.horizon or auto_horizon(bar_min, intraday))
    bucket = _bucket(p.index, bar_min, intraday)

    o = p["Open"].to_numpy(float)
    h = p["High"].to_numpy(float)
    l = p["Low"].to_numpy(float)
    c = p["Close"].to_numpy(float)
    lc = np.log(c)
    r = np.r_[np.nan, np.diff(lc)]
    bpd = _bars_per_day(p, intraday)
    hl = max(10, int(round(0.75 * bpd))) if intraday else 15
    warm = max(30, hl)

    # ---- pass 1: sigma without seasonality -> seasonal factors ---------------
    r2c = _winsor(r ** 2)
    v0 = pd.Series(r2c).ewm(halflife=hl, adjust=False, min_periods=20).mean().shift(1).to_numpy()
    u0sq = r2c / v0
    f2 = np.ones(nb)
    if intraday and nb > 1:
        ok = np.isfinite(u0sq)
        ok[:warm] = False
        s = pd.Series(np.minimum(u0sq[ok], 50.0))
        g = s.groupby(bucket[ok]).agg(["mean", "count"])
        raw = np.full(nb, np.nan)
        for b_, row in g.iterrows():
            if row["count"] >= 3:
                raw[int(b_)] = row["mean"]
        if np.isfinite(raw).sum() >= 2:
            idx_ok = np.where(np.isfinite(raw))[0]
            raw = np.interp(np.arange(nb), idx_ok, raw[idx_ok], period=nb)
        else:
            raw = np.ones(nb)
        if bar_min <= 30 and nb >= 24:                 # light circular smoothing
            raw = 0.25 * np.roll(raw, 1) + 0.5 * raw + 0.25 * np.roll(raw, -1)
        f2 = np.maximum(raw, 1e-3)
        f2 = f2 / np.mean(f2[bucket[ok]])

    # ---- pass 2: de-seasonalised EWMA variance --------------------------------
    d = r / np.sqrt(f2[bucket])
    d2c = _winsor(d ** 2)
    v = pd.Series(d2c).ewm(halflife=hl, adjust=False, min_periods=20).mean()
    var_state = v.to_numpy()                           # state AFTER bar t = forecast for bar t+1
    var_pred = v.shift(1).to_numpy()                   # forecast for bar t made at t-1
    sigma_long2 = float(np.nanmean(d2c[warm:]))
    sigma_last = float(np.sqrt(var_state[-1]))
    if not np.isfinite(sigma_last) or sigma_last <= 0:
        return None, "volatility could not be estimated"

    # ---- candle-shape library ---------------------------------------------------
    t_idx = np.arange(n)
    pc = np.r_[np.nan, c[:-1]]
    s_scale = np.sqrt(var_pred) * np.sqrt(f2[bucket])
    with np.errstate(divide="ignore", invalid="ignore"):
        zo = np.log(o / pc) / s_scale
        zh = np.log(h / pc) / s_scale
        zl = np.log(l / pc) / s_scale
        zc = r / s_scale
    stale = (h == l) & (o == c) & (r == 0.0)
    ok = (t_idx >= warm) & np.isfinite(zo + zh + zl + zc) & ~stale
    if ok.sum() < 100:
        return None, "not enough usable bars to build the candle library"
    # Remove the historical trend IN RETURN SPACE (a constant drift divided by a varying
    # scale would otherwise leave a bar-dependent residual drift in the shapes).
    r_ok = r[ok]
    lo_r, hi_r = np.quantile(r_ok, [0.005, 0.995])
    m_drift = float(np.mean(np.clip(r_ok, lo_r, hi_r)))
    zc = (r[ok] - m_drift) / s_scale[ok]
    zo, zh, zl = zo[ok], zh[ok], zl[ok]
    zo, zh, zl, zc = (np.clip(a, -10, 10) for a in (zo, zh, zl, zc))
    zc = zc - float(np.mean(zc))      # trend is already out, so what is left is pure sampling noise
    lib_bucket = bucket[ok]
    if intraday and nb > 1:           # no built-in time-of-day drift either: direction must come from the signal
        ser = pd.Series(zc)
        grp = ser.groupby(lib_bucket)
        bm = grp.transform("mean").to_numpy()
        cnt = grp.transform("count").to_numpy()
        zc = zc - np.where(cnt >= 5, bm, 0.0)
    sz = float(np.std(zc))
    if sz <= 0:
        return None, "degenerate return distribution"
    zo, zh, zl, zc = (a / sz for a in (zo, zh, zl, zc))

    # ---- vol-of-vol over the horizon -------------------------------------------
    sig_t = np.sqrt(np.where(np.isfinite(var_state), var_state, np.nan))
    if n - warm > H + 20:
        lr = np.log(sig_t[warm + H:] / sig_t[warm:-H])
        lr = lr[np.isfinite(lr)]
        tau = float(np.std(lr)) if len(lr) > 20 else 0.15
    else:
        tau = 0.15
    tau = float(np.clip(tau, 0.05, 0.40))

    # ---- signal edge ------------------------------------------------------------
    edge = EdgeStats(signal=cfg.signal)
    if cfg.signal != "none" and signal is not None:
        sg = signal.reindex(p.index).to_numpy(float)
        x = np.clip(sg / 100.0, -1.0, 1.0)
        edge.x_now = float(x[-1]) if np.isfinite(x[-1]) else 0.0
        dc = np.clip(d, -8 * np.sqrt(sigma_long2), 8 * np.sqrt(sigma_long2))
        dc = np.nan_to_num(dc)
        cs = np.cumsum(dc)
        rows = np.arange(warm, n - 1 - H)
        if len(rows) >= 60:
            fwd = cs[rows + H] - cs[rows]
            with np.errstate(divide="ignore", invalid="ignore"):
                y = fwd / (np.sqrt(var_state[rows]) * np.sqrt(H))
            xx = x[rows]
            m = np.isfinite(xx) & np.isfinite(y)
            xx, yy = xx[m], y[m]
            if len(xx) >= 60 and np.std(xx) > 1e-9:
                vx = np.var(xx)
                edge.beta = float(np.cov(xx, yy, ddof=0)[0, 1] / vx)
                edge.rho = float(np.corrcoef(xx, yy)[0, 1])
                edge.n_eff = float(len(xx) / H)
                if edge.n_eff > 3 and abs(edge.rho) < 0.999:
                    edge.t = float(edge.rho * np.sqrt((edge.n_eff - 2) / (1 - edge.rho ** 2)))
                big = np.abs(xx) >= 0.2
                if big.sum() >= 20:
                    edge.hit_rate = float(np.mean(np.sign(xx[big]) == np.sign(yy[big])))
                if edge.beta > 0 and edge.t > 1.0:
                    edge.weight = float(min(1.0, (edge.t - 1.0) / 2.0))
                    edge.note = (f"signal shows a measurable edge in this data (t={edge.t:.1f}); "
                                 f"drift applied at {edge.weight:.0%} weight")
                elif edge.beta <= 0:
                    edge.note = "signal has no positive predictive relationship in this data; drift = 0"
                else:
                    edge.note = f"signal edge not statistically supported (t={edge.t:.1f}); drift = 0"
            else:
                edge.note = "too little signal variation to estimate an edge; drift = 0"
        else:
            edge.note = "not enough history to estimate a signal edge; drift = 0"
        edge.drift_total = float(cfg.tilt * edge.weight * edge.beta * edge.x_now
                                 * sigma_last * np.sqrt(H))
    else:
        edge.note = "driftless forecast (signal = none)"

    return FittedModel(
        last_close=float(c[-1]), last_ts=p.index[-1], bar_min=bar_min, intraday=intraday,
        horizon=H, nb=nb, f2=f2, sigma_last=sigma_last, sigma_long=float(np.sqrt(sigma_long2)),
        tau=tau, zo=zo, zh=zh, zl=zl, zc=zc, lib_bucket=lib_bucket,
        future_ts=future_index(p, H, bar_min, intraday), edge=edge, hl=hl,
    ), ""


# -----------------------------------------------------------------------------
# simulation
# -----------------------------------------------------------------------------
def default_seed(model: FittedModel, cfg: ForecastConfig) -> int:
    base = int(pd.Timestamp(model.last_ts).value // 10 ** 9)
    return int((base * 2654435761 + model.horizon * 97 + cfg.n_paths) % (2 ** 32))


def simulate(model: FittedModel, cfg: Optional[ForecastConfig] = None,
             seed: Optional[int] = None) -> ForecastResult:
    cfg = cfg or ForecastConfig()
    seed = int(seed if seed is not None else (cfg.seed if cfg.seed is not None
                                              else default_seed(model, cfg)))
    rng = np.random.default_rng(seed)
    N, H = int(cfg.n_paths), model.horizon
    M = len(model.zc)
    a, b = cfg.garch_alpha, cfg.garch_beta
    omega = max(0.0, 1.0 - a - b) * model.sigma_long ** 2

    ts = model.future_ts
    bk = _bucket(ts, model.bar_min, model.intraday)
    fk = np.sqrt(model.f2[bk])

    # per-path volatility multiplier (uncertainty about the current vol level)
    if cfg.vol_uncertainty:
        tau = cfg.vol_unc_scale * model.tau
        mult = np.exp(rng.normal(-0.5 * tau ** 2, tau, N))
    else:
        mult = np.ones(N)
    v = (model.sigma_last * mult) ** 2

    # block bootstrap indices (time-of-day matched starts)
    L = int(max(1, min(cfg.block_len, M)))
    idx = np.empty((N, H), dtype=np.int64)
    ar = np.arange(M)
    for k0 in range(0, H, L):
        Le = min(L, H - k0)
        fits = ar <= M - Le
        pool = None
        if model.intraday and model.nb > 1:
            diff = (model.lib_bucket - bk[k0]) % model.nb
            circ = np.minimum(diff, model.nb - diff)
            cand = np.nonzero((circ <= cfg.tod_match) & fits)[0]
            if len(cand) >= 10:
                pool = cand
        if pool is None:
            pool = np.nonzero(fits)[0]
        starts = rng.choice(pool, size=N)
        idx[:, k0:k0 + Le] = starts[:, None] + np.arange(Le)[None, :]

    mu = model.edge.drift_total / H
    lp = np.full(N, np.log(model.last_close))
    O = np.empty((N, H)); Hh = np.empty((N, H)); Ll = np.empty((N, H)); C = np.empty((N, H))
    for k in range(H):
        j = idx[:, k]
        s = np.sqrt(v) * fk[k]
        o_ = lp + model.zo[j] * s
        c_ = lp + model.zc[j] * s + mu                  # the system's drift lives in the close
        h_ = np.maximum(lp + model.zh[j] * s, np.maximum(o_, c_))
        l_ = np.minimum(lp + model.zl[j] * s, np.minimum(o_, c_))
        O[:, k], Hh[:, k], Ll[:, k], C[:, k] = o_, h_, l_, c_
        lp = c_
        v = omega + a * (model.zc[j] ** 2) * v + b * v
    O, Hh, Ll, C = (np.exp(x) for x in (O, Hh, Ll, C))

    sigma_bar = model.sigma_last * fk[0]
    sigma_h = model.sigma_last * np.sqrt(np.sum(model.f2[bk]))
    notes = []
    if model.edge.note:
        notes.append(model.edge.note)
    return ForecastResult(
        ts=ts, O=O, H=Hh, L=Ll, C=C, last_close=model.last_close, last_ts=model.last_ts,
        edge=model.edge, sigma_bar_pct=100.0 * sigma_bar, sigma_h_pct=100.0 * sigma_h,
        seed=seed, cfg=cfg, notes=notes)


def run_forecast(df: pd.DataFrame, signal: Optional[pd.Series] = None,
                 cfg: Optional[ForecastConfig] = None) -> Tuple[Optional[ForecastResult], str]:
    cfg = cfg or ForecastConfig()
    model, why = fit_model(df, signal, cfg)
    if model is None:
        return None, why
    return simulate(model, cfg), ""


# -----------------------------------------------------------------------------
# summaries
# -----------------------------------------------------------------------------
def quantile_paths(res: ForecastResult) -> Dict[int, np.ndarray]:
    return {q: np.percentile(res.C, q, axis=0) for q in QUANTILES}


def path_rv(res: ForecastResult) -> np.ndarray:
    """Realised variance of every simulated path (sum of squared bar log-returns)."""
    prev = np.concatenate([np.full((res.C.shape[0], 1), res.last_close), res.C[:, :-1]], axis=1)
    return np.sum(np.log(res.C / prev) ** 2, axis=1)


def pick_path(res: ForecastResult, scenario: str, band: float = 0.08) -> Optional[int]:
    """
    Pick ONE simulated path to draw as candles for a scenario ("median" / "bull" / "bear").

    The path must END near the scenario's quantile (rank within +/- `band`), and among those
    we take the one whose realised volatility is closest to the ensemble's typical value.
    (Picking the path that hugs the quantile CURVE would systematically choose the quietest
    path and draw unrealistically small candles.)
    """
    q = {"median": 0.50, "bull": 0.75, "bear": 0.25}.get(scenario)
    if q is None:
        return None
    fin = res.C[:, -1]
    rank = (np.argsort(np.argsort(fin)) + 0.5) / len(fin)
    cand = np.nonzero(np.abs(rank - q) <= band)[0]
    if len(cand) < 5:                                       # tiny ensembles: fall back to the curve match
        target = np.log(np.percentile(res.C, 100 * q, axis=0))
        return int(np.argmin(np.sum((np.log(res.C) - target[None, :]) ** 2, axis=1)))
    rv = path_rv(res)
    return int(cand[np.argmin(np.abs(np.log(rv[cand] / np.median(rv))))])


def summary(res: ForecastResult) -> Dict[str, float]:
    fin = res.C[:, -1]
    lc = res.last_close
    q = quantile_paths(res)
    n = len(fin)
    p_up = float(np.mean(fin > lc))
    return {
        "p_up": p_up,
        "p_up_mc_err": float(1.96 * np.sqrt(max(p_up * (1 - p_up), 1e-9) / n)),
        "median_move": float(q[50][-1] - lc),
        "median_move_pct": float(100 * (q[50][-1] / lc - 1)),
        "lo80": float(np.percentile(fin, 10)), "hi80": float(np.percentile(fin, 90)),
        "lo90": float(q[5][-1]), "hi90": float(q[95][-1]),
        "exp_high": float(np.median(res.H.max(axis=1))),
        "exp_low": float(np.median(res.L.min(axis=1))),
    }


def touch_probs(res: ForecastResult, zones: pd.DataFrame) -> pd.DataFrame:
    """Probability that price trades into each zone within the horizon."""
    rows = []
    hi_path, lo_path = res.H, res.L
    for z in zones.itertuples():
        hit = (hi_path >= z.lo) & (lo_path <= z.hi)
        any_hit = hit.any(axis=1)
        first = np.where(any_hit, hit.argmax(axis=1), -1)
        rows.append({
            "price": z.price, "lo": z.lo, "hi": z.hi,
            "role": getattr(z, "role", ""), "sources": getattr(z, "sources", ""),
            "p_touch": float(any_hit.mean()),
            "median_bars": float(np.median(first[any_hit])) + 1 if any_hit.any() else np.nan,
        })
    return pd.DataFrame(rows)


def plan_outcomes(res: ForecastResult, plan: Optional[Dict[str, object]]) -> Optional[Dict[str, float]]:
    """
    Play the trade plan through every simulated path.
      * entry is a limit at plan['entry'] (filled when price trades through it)
      * stop beats target when both occur in one bar (conservative)
      * if neither is hit by the horizon, exit at the last close (timeout)
    """
    if not plan or not plan.get("t1"):
        return None
    side = 1 if plan["side"] == "LONG" else -1
    entry, stop, t1 = float(plan["entry"]), float(plan["stop"]), float(plan["t1"][0])
    risk = abs(entry - stop)
    if risk <= 0:
        return None
    Hh, Ll, C = res.H, res.L, res.C
    N, H = C.shape
    if side == 1:
        fill_hit = Ll <= entry
        stop_hit = Ll <= stop
        tgt_hit = Hh >= t1
    else:
        fill_hit = Hh >= entry
        stop_hit = Hh >= stop
        tgt_hit = Ll <= t1
    filled = fill_hit.any(axis=1)
    k_fill = np.where(filled, fill_hit.argmax(axis=1), H)
    cols = np.arange(H)[None, :]
    after = cols >= k_fill[:, None]                      # same bar as the fill counts for the stop
    st = stop_hit & after
    tg = tgt_hit & (cols > k_fill[:, None])              # target needs a LATER bar than the fill
    k_stop = np.where(st.any(axis=1), st.argmax(axis=1), H + 1)
    k_tgt = np.where(tg.any(axis=1), tg.argmax(axis=1), H + 1)
    hit_stop = filled & (k_stop <= k_tgt) & (k_stop <= H)
    hit_tgt = filled & (k_tgt < k_stop) & (k_tgt <= H)
    timeout = filled & ~hit_stop & ~hit_tgt
    rr1 = abs(t1 - entry) / risk
    R = np.zeros(N)
    R[hit_stop] = -1.0
    R[hit_tgt] = rr1
    R[timeout] = side * (C[timeout, -1] - entry) / risk
    nf = max(int(filled.sum()), 1)
    return {
        "p_fill": float(filled.mean()),
        "p_t1": float(hit_tgt.sum() / N), "p_stop": float(hit_stop.sum() / N),
        "p_timeout": float(timeout.sum() / N),
        "p_t1_given_fill": float(hit_tgt.sum() / nf), "p_stop_given_fill": float(hit_stop.sum() / nf),
        "exp_R_given_fill": float(R[filled].sum() / nf) if filled.any() else 0.0,
        "rr1": float(rr1),
    }


# -----------------------------------------------------------------------------
# walk-forward report card
# -----------------------------------------------------------------------------
def _crps(ens: np.ndarray, y: float) -> float:
    """Ensemble CRPS (lower is better)."""
    x = np.sort(ens)
    n = len(x)
    term1 = np.mean(np.abs(x - y))
    i = np.arange(1, n + 1)
    term2 = np.sum((2 * i - n - 1) * x) / (n * n)        # = 0.5 * mean |xi - xj|
    return float(term1 - term2)


def walk_forward(df: pd.DataFrame, signal: Optional[pd.Series] = None,
                 cfg: Optional[ForecastConfig] = None, n_paths: int = 300,
                 max_origins: int = 60, horizon: Optional[int] = None) -> Tuple[pd.DataFrame, Dict[str, float]]:
    """
    Forecast from many past origins (using only data up to each origin) and
    score the outcome.  Origins are spaced one horizon apart (non-overlapping).
    """
    cfg = cfg or ForecastConfig()
    p = _prepare(df)
    n = len(p)
    bar_min = _bar_minutes(p.index)
    intraday = bar_min < 600.0
    H = int(horizon or cfg.horizon or auto_horizon(bar_min, intraday))
    sig = signal.reindex(p.index) if signal is not None else None
    first = cfg.min_history + 50
    origins = list(range(first, n - 1 - H, H))
    if len(origins) > max_origins:
        origins = origins[-max_origins:]
    if not origins:
        return pd.DataFrame(), {"n_origins": 0}
    lcfg = replace(cfg, n_paths=n_paths)
    c = p["Close"].to_numpy(float)
    rows = []
    for t in origins:
        sub = p.iloc[:t + 1]
        sg = sig.iloc[:t + 1] if sig is not None else None      # signal truncated: no look-ahead
        model, why = fit_model(sub, sg, lcfg, H)
        if model is None:
            continue
        res = simulate(model, lcfg, seed=7919 + t)
        fin = np.log(res.C[:, -1] / model.last_close)
        base = fin - model.edge.drift_total                      # identical paths without drift
        y = float(np.log(c[t + H] / c[t]))
        sigma_h = model.sigma_last * np.sqrt(np.sum(model.f2[_bucket(model.future_ts, bar_min, intraday)]))
        rng = np.random.default_rng(31 + t)
        naive = rng.normal(0.0, sigma_h, n_paths)                # plain random walk, no seasonality
        pit = float(np.mean(fin < y))
        q05, q95 = np.percentile(fin, [5, 95])
        q25, q75 = np.percentile(fin, [25, 75])
        rows.append({
            "origin": p.index[t], "realized_pct": 100 * (np.exp(y) - 1),
            "median_pct": 100 * (np.exp(np.median(fin)) - 1),
            "drift_pct": 100 * (np.exp(model.edge.drift_total) - 1),
            "pit": pit,
            "in50": bool(q25 <= y <= q75), "in90": bool(q05 <= y <= q95),
            "dir_hit": bool(np.sign(np.median(fin)) == np.sign(y)) if abs(np.median(fin)) > 1e-12 else np.nan,
            "crps_model": _crps(fin, y), "crps_nodrift": _crps(base, y), "crps_naive": _crps(naive, y),
            "edge_w": model.edge.weight,
        })
    rep = pd.DataFrame(rows)
    if rep.empty:
        return rep, {"n_origins": 0}
    n_o = len(rep)
    d_drift = rep["crps_nodrift"] - rep["crps_model"]
    d_naive = rep["crps_naive"] - rep["crps_model"]

    def tstat(x):
        s = x.std(ddof=1)
        return float(x.mean() / (s / np.sqrt(len(x)))) if s > 0 and len(x) > 2 else 0.0
    dd = rep["dir_hit"].dropna().astype(float)
    summ = {
        "n_origins": n_o, "horizon": H,
        "coverage50": float(rep["in50"].mean()), "coverage90": float(rep["in90"].mean()),
        "dir_hit_rate": float(dd.mean()) if len(dd) else np.nan,
        "dir_n": int(len(dd)),
        "skill_vs_nodrift": float(1 - rep["crps_model"].mean() / rep["crps_nodrift"].mean()),
        "skill_vs_nodrift_t": tstat(d_drift),
        "skill_vs_naive": float(1 - rep["crps_model"].mean() / rep["crps_naive"].mean()),
        "skill_vs_naive_t": tstat(d_naive),
        "drift_active_share": float((rep["edge_w"] > 0).mean()),
        "se_coverage90": float(np.sqrt(0.9 * 0.1 / n_o)),
    }
    return rep, summ

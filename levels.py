"""
Execution-level engine for the Gold Scalper.

Turns the direction bias into WHERE-to-act zones, fully automatically:

  1. Collect candidate levels from independent sources
        vwap      session VWAP, +/-1 and +/-2 sigma, previous session's closing VWAP
        session   prior-day high / low / close, Asia range, London range,
                  New York opening range
        structure last swing high / low, broken-pivot retest (BOS / CHoCH level),
                  swing-range equilibrium (50%), 4h / daily / weekly swing levels
        volume    previous session POC / value-area high / value-area low
        round     round-number grid (default every $25)
  2. Merge nearby levels into ZONES (width scaled by a reference ATR)
  3. Score each zone by CONFLUENCE: independent source groups count fully,
     extra levels inside the same group only add a small bonus
  4. Let the bias pick the side -> entry zone, stop, targets, R:R

All timestamps are assumed to be New York wall-clock time (what yfinance returns
for futures once tz is stripped).  Session windows are configurable.

Everything is computed "as of the last bar" and only uses data up to it.
(HTF swing levels may include a still-forming higher-TF bar; they are meant
for live display, not for replaying history bar-by-bar.)
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

try:
    from .bias import BiasResult, _prepare, _atr_safe, _resample_ohlc, structure_tf
except ImportError:
    from bias import BiasResult, _prepare, _atr_safe, _resample_ohlc, structure_tf


# -----------------------------------------------------------------------------
# Configuration
# -----------------------------------------------------------------------------
_GROUP = {
    "vwap": "vwap", "vwap_band": "vwap", "prev_vwap": "vwap",
    "pd_hl": "session", "pd_close": "session", "asia": "session",
    "london": "session", "ny_or": "session",
    "swing": "structure", "retest": "structure", "equil": "structure", "htf": "structure",
    "profile": "volume",
    "round": "round",
}


@dataclass
class LevelsConfig:
    enabled: bool = True

    # sessions, New York wall-clock "HH:MM"  (Globex day opens 18:00)
    asia: Tuple[str, str] = ("18:00", "03:00")
    london: Tuple[str, str] = ("03:00", "08:00")
    ny_or_start: str = "08:20"            # COMEX open / just before the 8:30 data release
    ny_or_minutes: int = 30
    ny_session: Tuple[str, str] = ("08:20", "16:00")     # shading only
    session_shift_hours: float = 6.0                     # must match BiasConfig

    # geometry (all in units of the reference ATR)
    zone_width_atr: float = 0.25
    merge_atr: float = 0.35
    max_dist_atr: float = 3.0
    stop_buffer_atr: float = 0.35

    # selection
    min_score: float = 2.0                # zones below this are not shown
    min_entry_score: float = 3.0          # entry zones need real confluence
    min_rr: float = 1.5
    top_n: int = 8
    round_step: float = 25.0              # 0 disables

    weights: Dict[str, float] = field(default_factory=lambda: {
        "vwap": 2.0, "vwap_band": 1.0, "prev_vwap": 1.5,
        "pd_hl": 2.0, "pd_close": 1.0, "asia": 1.0, "london": 1.0, "ny_or": 2.0,
        "swing": 1.5, "retest": 2.0, "equil": 1.0, "htf": 2.0,
        "profile": 1.5, "round": 0.75,
    })


@dataclass
class LevelsResult:
    zones: pd.DataFrame                   # one row per zone (see columns in _zones)
    plan: Optional[Dict[str, object]]     # entry / stop / targets, or None
    raw: pd.DataFrame                     # every candidate level before merging
    atr_ref: float
    price: float
    ts: pd.Timestamp
    session_start: Optional[pd.Timestamp]
    bias: float
    notes: List[str]


# -----------------------------------------------------------------------------
# helpers
# -----------------------------------------------------------------------------
def _mins(hhmm: str) -> int:
    h, m = hhmm.split(":")
    return int(h) * 60 + int(m)


def _in_window(minute_of_day: np.ndarray, start: str, end: str) -> np.ndarray:
    s, e = _mins(start), _mins(end)
    return ((minute_of_day >= s) & (minute_of_day < e)) if s <= e \
        else ((minute_of_day >= s) | (minute_of_day < e))


def _atr_reference(p: pd.DataFrame, intraday: bool) -> float:
    """ATR(14) on 1h bars for intraday data (daily bars for daily data)."""
    try:
        q = _resample_ohlc(p, "1h") if intraday else p
        a = _atr_safe(q["High"], q["Low"], q["Close"], 14)
        v = float(a.iloc[-1])
        if np.isfinite(v) and v > 0:
            return v
    except Exception:
        pass
    return float(_atr_safe(p["High"], p["Low"], p["Close"], 14).iloc[-1]) or 1.0


def _profile(sub: pd.DataFrame, bin_w: float) -> Optional[Tuple[float, float, float]]:
    """POC, value-area low, value-area high (70% of volume) from typical-price bins."""
    vol = sub["Volume"].fillna(0.0).clip(lower=0.0)
    if len(sub) < 8 or vol.sum() <= 0 or bin_w <= 0:
        return None
    tp = ((sub["High"] + sub["Low"] + sub["Close"]) / 3.0).to_numpy()
    lo, hi = float(tp.min()), float(tp.max())
    nb = max(5, int(np.ceil((hi - lo) / bin_w)) + 1)
    hist, edges = np.histogram(tp, bins=nb, range=(lo, hi + 1e-9), weights=vol.to_numpy())
    centers = (edges[:-1] + edges[1:]) / 2.0
    poc = int(np.argmax(hist))
    a = b = poc
    acc, target = float(hist[poc]), 0.70 * float(hist.sum())
    while acc < target and (a > 0 or b < nb - 1):
        down = hist[a - 1] if a > 0 else -1.0
        up = hist[b + 1] if b < nb - 1 else -1.0
        if up >= down:
            b += 1
            acc += float(hist[b])
        else:
            a -= 1
            acc += float(hist[a])
    return float(centers[poc]), float(centers[a]), float(centers[b])


# -----------------------------------------------------------------------------
# candidate levels
# -----------------------------------------------------------------------------
def _collect(p: pd.DataFrame, f: pd.DataFrame, bres: BiasResult,
             cfg: LevelsConfig, atr_ref: float) -> Tuple[List[dict], Optional[pd.Timestamp], List[str]]:
    W = cfg.weights
    out: List[dict] = []
    notes: List[str] = []
    session_start = None

    def add(price, src, label):
        if price is not None and np.isfinite(price):
            out.append({"price": float(price), "src": src, "label": label,
                        "group": _GROUP[src], "w": float(W.get(src, 1.0))})

    last = f.iloc[-1]

    # --- VWAP family ------------------------------------------------------
    if pd.notna(last["vwap"]):
        v = float(last["vwap"])
        band = float(last["vwap_hi"] - last["vwap"])
        add(v, "vwap", "VWAP")
        if band > 0:
            for k in (1, 2):
                add(v + k * band, "vwap_band", f"VWAP +{k}σ")
                add(v - k * band, "vwap_band", f"VWAP -{k}σ")

    # --- sessions ---------------------------------------------------------
    if bres.intraday:
        shift = pd.Timedelta(hours=cfg.session_shift_hours)
        key = pd.Series((p.index + shift).normalize(), index=p.index)
        cur_key = key.iloc[-1]
        uniq = key.drop_duplicates().tolist()
        cur = p[key == cur_key]
        session_start = cur.index[0]
        mod = (cur.index.hour * 60 + cur.index.minute).to_numpy()

        if len(uniq) >= 2:
            prev_key = uniq[-2]
            prev = p[key == prev_key]
            if len(prev) >= 8:
                add(prev["High"].max(), "pd_hl", "PDH")
                add(prev["Low"].min(), "pd_hl", "PDL")
                add(prev["Close"].iloc[-1], "pd_close", "PDC")
                pv = f["vwap"][key == prev_key].dropna()
                if len(pv):
                    add(pv.iloc[-1], "prev_vwap", "prev VWAP")
                prof = _profile(prev, 0.05 * atr_ref)
                if prof:
                    poc, val, vah = prof
                    add(poc, "profile", "POC")
                    add(val, "profile", "VAL")
                    add(vah, "profile", "VAH")
            else:
                notes.append("previous session too short for prior-day levels")

        for name, win in (("asia", cfg.asia), ("london", cfg.london)):
            m = _in_window(mod, *win)
            if m.sum() >= 2:
                sub = cur[m]
                tag = "Asia" if name == "asia" else "London"
                add(sub["High"].max(), name, f"{tag} high")
                add(sub["Low"].min(), name, f"{tag} low")

        s = _mins(cfg.ny_or_start)
        e = s + int(cfg.ny_or_minutes)
        m = (mod >= s) & (mod < e)
        last_mod = int(mod[-1])
        if m.sum() >= 1 and last_mod >= e:          # opening range is complete
            sub = cur[m]
            add(sub["High"].max(), "ny_or", "NY OR high")
            add(sub["Low"].min(), "ny_or", "NY OR low")
    else:
        if len(p) >= 2:                             # daily data: previous bar
            add(p["High"].iloc[-2], "pd_hl", "PDH")
            add(p["Low"].iloc[-2], "pd_hl", "PDL")
            add(p["Close"].iloc[-2], "pd_close", "PDC")

    # --- structure --------------------------------------------------------
    hi, lo = last.get("piv_hi", np.nan), last.get("piv_lo", np.nan)
    add(hi, "swing", "swing high")
    add(lo, "swing", "swing low")
    if pd.notna(hi) and pd.notna(lo) and hi > lo:
        add((hi + lo) / 2.0, "equil", "equilibrium 50%")
    if "struct_evt" in f.columns:
        nz = f.index[f["struct_evt"] != 0]
        if len(nz):
            t = nz[-1]
            e = float(f.at[t, "struct_evt"])
            lvl = f.at[t, "piv_hi"] if e > 0 else f.at[t, "piv_lo"]
            kind = "CHoCH" if abs(e) == 2 else "BOS"
            add(lvl, "retest", f"{kind} {'▲' if e > 0 else '▼'} retest")
    for rule in bres.htf:
        if rule not in ("4h", "1D", "1W"):
            continue
        try:
            hp = _resample_ohlc(p, rule)
            if len(hp) >= 12:
                st = structure_tf(hp["High"], hp["Low"], hp["Close"], 3)
                add(st["H1"].iloc[-1], "htf", f"{rule} swing high")
                add(st["L1"].iloc[-1], "htf", f"{rule} swing low")
        except Exception:
            continue

    # --- round numbers ----------------------------------------------------
    if cfg.round_step and cfg.round_step > 0:
        price = float(p["Close"].iloc[-1])
        base = np.floor(price / cfg.round_step) * cfg.round_step
        for k in (-1, 0, 1, 2):
            add(base + k * cfg.round_step, "round", f"{base + k * cfg.round_step:,.0f}")

    return out, session_start, notes


# -----------------------------------------------------------------------------
# merge -> zones
# -----------------------------------------------------------------------------
def _zones(raw: pd.DataFrame, price: float, atr_ref: float, cfg: LevelsConfig) -> pd.DataFrame:
    cols = ["price", "lo", "hi", "score", "n_groups", "sources", "dist_atr"]
    if raw.empty:
        return pd.DataFrame(columns=cols)
    merge = cfg.merge_atr * atr_ref
    half = 0.5 * cfg.zone_width_atr * atr_ref
    r = raw[(raw["price"] - price).abs() <= cfg.max_dist_atr * atr_ref] \
        .sort_values("price").reset_index(drop=True)
    if r.empty:
        return pd.DataFrame(columns=cols)

    clusters, cur = [], [0]
    for i in range(1, len(r)):
        if (r.at[i, "price"] - r.at[cur[-1], "price"] <= merge
                and r.at[i, "price"] - r.at[cur[0], "price"] <= 2 * merge):
            cur.append(i)
        else:
            clusters.append(cur)
            cur = [i]
    clusters.append(cur)

    rows = []
    for idx in clusters:
        c = r.loc[idx]
        score = 0.0
        for _, g in c.groupby("group"):
            score += g["w"].max() + 0.25 * (g["w"].sum() - g["w"].max())
        zp = float(np.average(c["price"], weights=c["w"]))
        rows.append({
            "price": zp,
            "lo": float(c["price"].min() - half), "hi": float(c["price"].max() + half),
            "score": round(float(score), 2), "n_groups": int(c["group"].nunique()),
            "sources": " + ".join(dict.fromkeys(c.sort_values("w", ascending=False)["label"])),
            "dist_atr": (zp - price) / atr_ref,
        })
    return pd.DataFrame(rows, columns=cols)


def _assign_roles(z: pd.DataFrame, price: float, bias: float, neutral_band: float) -> pd.DataFrame:
    if z.empty:
        z["role"] = []
        return z
    below = z["hi"] < price
    above = z["lo"] > price
    if bias > neutral_band:
        role = np.where(below, "Buy zone", np.where(above, "Target", "At price"))
    elif bias < -neutral_band:
        role = np.where(above, "Sell zone", np.where(below, "Target", "At price"))
    else:
        role = np.where(below, "Support", np.where(above, "Resistance", "At price"))
    z = z.copy()
    z["role"] = role
    return z


def _plan(z: pd.DataFrame, price: float, bias: float, atr_ref: float,
          cfg: LevelsConfig, neutral_band: float) -> Optional[Dict[str, object]]:
    if z.empty or abs(bias) <= neutral_band:
        return None
    side = 1 if bias > 0 else -1
    want = "Buy zone" if side == 1 else "Sell zone"
    cand = z[(z["role"] == want) & (z["score"] >= cfg.min_entry_score)].copy()
    if cand.empty:
        return None
    # best confluence first; among similar scores prefer the closer zone
    cand["rank"] = cand["score"] - 0.5 * cand["dist_atr"].abs()
    best = cand.sort_values("rank", ascending=False).iloc[0]
    entry = float(best["hi"] if side == 1 else best["lo"])       # edge nearest to price
    stop = float(best["lo"] - cfg.stop_buffer_atr * atr_ref) if side == 1 \
        else float(best["hi"] + cfg.stop_buffer_atr * atr_ref)
    risk = abs(entry - stop)
    if risk <= 0:
        return None
    tg = z[(z["role"] == "Target") & (z["score"] >= cfg.min_score)]
    tg = tg[(tg["price"] - entry) * side > 0].copy()
    tg["d"] = (tg["price"] - entry) * side
    tg = tg.sort_values("d")
    t1 = t2 = None
    for _, row in tg.iterrows():
        rr = row["d"] / risk
        if t1 is None and rr >= cfg.min_rr:
            t1 = (float(row["price"]), float(rr), str(row["sources"]))
        elif t1 is not None and t2 is None:
            t2 = (float(row["price"]), float(rr), str(row["sources"]))
    return {
        "side": "LONG" if side == 1 else "SHORT",
        "entry": entry, "entry_zone": (float(best["lo"]), float(best["hi"])),
        "entry_score": float(best["score"]), "entry_sources": str(best["sources"]),
        "stop": stop, "risk": risk,
        "t1": t1, "t2": t2,
        "in_zone": bool(best["lo"] <= price <= best["hi"]),
        "valid": t1 is not None,        # False => no target gives >= min_rr
    }


# -----------------------------------------------------------------------------
# public API
# -----------------------------------------------------------------------------
def compute_levels(df: pd.DataFrame, bias_res: BiasResult,
                   cfg: Optional[LevelsConfig] = None, neutral_band: float = 20.0) -> LevelsResult:
    cfg = cfg or LevelsConfig()
    p = _prepare(df)
    f = bias_res.frame.reindex(p.index)
    price = float(p["Close"].iloc[-1])
    ts = p.index[-1]
    bias = float(f["bias"].iloc[-1])
    atr_ref = _atr_reference(p, bias_res.intraday)

    raw_list, session_start, notes = _collect(p, f, bias_res, cfg, atr_ref)
    raw = pd.DataFrame(raw_list, columns=["price", "src", "label", "group", "w"])
    z = _zones(raw, price, atr_ref, cfg)
    z = z[z["score"] >= cfg.min_score].copy() if len(z) else z
    z = _assign_roles(z, price, bias, neutral_band)
    plan = _plan(z, price, bias, atr_ref, cfg, neutral_band)
    if len(z) > cfg.top_n:
        keep = z.assign(_r=z["score"] - 0.25 * z["dist_atr"].abs()) \
                .sort_values("_r", ascending=False).head(cfg.top_n).index
        z = z.loc[keep]
    z = z.sort_values("price", ascending=False).reset_index(drop=True)
    return LevelsResult(z, plan, raw, atr_ref, price, ts, session_start, bias, notes)

"""
Self-checks for levels.py  (run:  python test_levels.py)
Synthetic data only: verifies level MECHANICS (exact session values, merging,
plan geometry, graceful degradation).  It says nothing about whether the
levels have an edge - measure that with real touches.
"""
import numpy as np
import pandas as pd

from bias import compute_bias, BiasConfig
from levels import (LevelsConfig, compute_levels, _in_window, _profile)
from test_bias import make_ohlcv


def session_frame(stop_at="2026-03-04 09:15", vol=True):
    """Two Globex days (NY wall-clock). Day A = Mar-3 key, Day B = Mar-4 key."""
    idx = pd.date_range("2026-03-02 18:00", stop_at, freq="15min")
    rng = np.random.default_rng(1)
    c = 2003 + rng.normal(0, 0.4, len(idx)).cumsum() * 0.05
    c = np.clip(c, 1999.0, 2007.0)
    df = pd.DataFrame({"Open": c, "High": c + 0.3, "Low": c - 0.3, "Close": c}, index=idx)
    df["Volume"] = (rng.integers(100, 400, len(idx)).astype(float)) if vol else 0.0

    def put(ts, hi=None, lo=None):
        t = pd.Timestamp(ts)
        if hi is not None: df.loc[t, "High"] = hi
        if lo is not None: df.loc[t, "Low"] = lo
    put("2026-03-03 11:00", hi=2050.0)           # PDH  (day A)
    put("2026-03-03 14:00", lo=1950.0)           # PDL  (day A)
    put("2026-03-03 16:00", hi=2002.0, lo=2001.0)  # keep close sensible
    put("2026-03-03 23:00", hi=2020.0)           # Asia high (day B)
    put("2026-03-04 01:00", lo=1985.0)           # Asia low
    put("2026-03-04 05:00", hi=2018.0)           # London high
    put("2026-03-04 04:00", lo=1990.0)           # London low
    put("2026-03-04 08:30", hi=2012.0)           # NY OR high
    put("2026-03-04 08:45", lo=1996.0)           # NY OR low
    return df


def lvl(lv, label):
    r = lv.raw[lv.raw["label"] == label]
    return None if r.empty else float(r["price"].iloc[0])


def run(df, cfg=None):
    br = compute_bias(df, BiasConfig())
    return compute_levels(df, br, cfg or LevelsConfig())


def test_exact_session_levels():
    lv = run(session_frame())
    exp = {"PDH": 2050.0, "PDL": 1950.0, "Asia high": 2020.0, "Asia low": 1985.0,
           "London high": 2018.0, "London low": 1990.0,
           "NY OR high": 2012.0, "NY OR low": 1996.0}
    for k, v in exp.items():
        got = lvl(lv, k)
        assert got is not None and abs(got - v) < 1e-9, (k, got, v)
    assert lvl(lv, "PDC") is not None and lvl(lv, "prev VWAP") is not None
    print("  ok PDH/PDL/Asia/London/NY-OR/PDC/prev-VWAP are exact")


def test_or_waits_until_complete():
    lv = run(session_frame(stop_at="2026-03-04 08:30"))      # OR still forming
    assert lvl(lv, "NY OR high") is None and lvl(lv, "NY OR low") is None
    lv2 = run(session_frame(stop_at="2026-03-04 09:00"))
    assert lvl(lv2, "NY OR high") == 2012.0
    print("  ok NY opening range only appears once the window is complete")


def test_windows_wrap_midnight():
    m = np.array([17 * 60 + 59, 18 * 60, 23 * 60 + 59, 0, 2 * 60 + 59, 3 * 60])
    assert _in_window(m, "18:00", "03:00").tolist() == [False, True, True, True, True, False]
    assert _in_window(np.array([479, 480, 779, 780]), "08:00", "13:00").tolist() == [False, True, True, False]
    print("  ok session windows incl. midnight wrap")


def test_profile():
    n = 200
    idx = pd.date_range("2026-03-03 09:00", periods=n, freq="15min")
    px = np.r_[np.full(120, 2000.0), np.linspace(2000, 2010, 80)]
    sub = pd.DataFrame({"High": px + .1, "Low": px - .1, "Close": px,
                        "Volume": np.where(px == 2000.0, 1000.0, 50.0)}, index=idx)
    poc, val, vah = _profile(sub, 0.25)
    assert abs(poc - 2000.0) < 0.3 and val <= poc <= vah, (poc, val, vah)
    assert _profile(sub.assign(Volume=0.0), 0.25) is None
    print("  ok volume profile: POC at the heavy price, VAL <= POC <= VAH, None without volume")


def test_merge_and_confluence():
    lv = run(session_frame(stop_at="2026-03-04 14:00"))
    z = lv.zones
    assert (z["lo"] < z["hi"]).all()
    assert (z["score"] >= LevelsConfig().min_score).all()
    # zones never overlap by construction beyond the merge distance
    zz = z.sort_values("price")
    assert (zz["price"].diff().dropna() > 0).all()
    # independent groups count more than stacking inside one group
    from levels import _zones
    raw = pd.DataFrame([
        {"price": 100.0, "src": "vwap", "label": "a", "group": "vwap", "w": 2.0},
        {"price": 100.05, "src": "vwap_band", "label": "b", "group": "vwap", "w": 1.0},
        {"price": 100.1, "src": "pd_hl", "label": "c", "group": "session", "w": 2.0}])
    zs = _zones(raw, 100.0, 1.0, LevelsConfig())
    assert len(zs) == 1 and abs(zs["score"].iloc[0] - (2.0 + 0.25 * 1.0 + 2.0)) < 1e-9, zs
    print("  ok clustering + confluence scoring (groups count fully, stacking only 25%)")


def test_plan_geometry_both_sides():
    seen = set()
    for seed in range(40):
        df = make_ohlcv(900, "15min", seed=seed)
        lv = run(df)
        pl = lv.plan
        if not pl:
            continue
        seen.add(pl["side"])
        if pl["side"] == "LONG":
            assert pl["stop"] < pl["entry_zone"][0] <= pl["entry"] <= pl["entry_zone"][1]
        else:
            assert pl["stop"] > pl["entry_zone"][1] >= pl["entry"] >= pl["entry_zone"][0]
        for t in (pl["t1"], pl["t2"]):
            if t:
                assert (t[0] - pl["entry"]) * (1 if pl["side"] == "LONG" else -1) > 0
        if pl["t1"]:
            assert pl["t1"][1] >= LevelsConfig().min_rr - 1e-9
        assert abs(pl["bias"] if "bias" in pl else lv.bias) > 0
    assert seen == {"LONG", "SHORT"}, seen
    print("  ok plan geometry (stop beyond zone, targets on the far side, R:R >= min) for LONG and SHORT")


def test_neutral_has_no_plan():
    for seed in range(40):
        lv = run(make_ohlcv(900, "1h", seed=seed))
        if abs(lv.bias) <= 20:
            assert lv.plan is None
            assert set(lv.zones["role"]) <= {"Support", "Resistance", "At price"}
            print("  ok neutral bias -> no plan, zones are plain support / resistance")
            return
    raise AssertionError("no neutral case found")


def test_degradation():
    df = session_frame()
    for name, d in {"close-only": df[["Close"]], "no-volume": df.drop(columns=["Volume"]),
                    "zero-volume": session_frame(vol=False)}.items():
        lv = run(d)
        assert np.isfinite(lv.atr_ref) and lv.atr_ref > 0
    assert "profile" not in set(run(df.drop(columns=["Volume"])).raw["src"])
    d = run(make_ohlcv(500, "1D", seed=2))
    assert {"ny_or", "asia", "london", "profile"}.isdisjoint(set(d.raw["src"]))
    short = run(make_ohlcv(40, "15min", seed=2))        # barely enough bars
    assert short.price > 0
    print("  ok degradation: close-only, no/zero volume, daily bars, very short history")


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            print(name)
            fn()
    print("ALL LEVEL TESTS PASSED")

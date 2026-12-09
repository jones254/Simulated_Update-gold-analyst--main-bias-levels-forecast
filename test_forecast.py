"""
Self-checks for forecast.py  (run:  python test_forecast.py)

Everything is tested against SYNTHETIC gold-like data whose true process is known
(Globex schedule, NY-session volatility, GARCH volatility, fat tails, optional
signal-driven drift).  This verifies the simulator's MECHANICS and CALIBRATION
under a known truth.  It cannot tell you how well it forecasts real gold; use the
in-app walk-forward report card on your own data for that.
"""
import numpy as np
import pandas as pd

from forecast import (ForecastConfig, fit_model, simulate, run_forecast, quantile_paths,
                      pick_path, summary, touch_probs, plan_outcomes, walk_forward,
                      future_index, ForecastResult, EdgeStats, _crps)


# -----------------------------------------------------------------------------
# gold-like generator
# -----------------------------------------------------------------------------
def gold_index(weeks=6, start="2026-01-04"):
    """15m bars on the Globex schedule (NY time): Sun 18:00 -> Fri 17:00, break 17:00-18:00."""
    out = []
    d0 = pd.Timestamp(start)                       # a Sunday
    for w in range(weeks):
        for k in range(6):                         # Sun..Fri
            day = d0 + pd.Timedelta(days=7 * w + k)
            if k == 0:
                mins = range(18 * 60, 24 * 60, 15)
            elif k in (1, 2, 3, 4):
                mins = list(range(0, 17 * 60, 15)) + list(range(18 * 60, 24 * 60, 15))
            else:
                mins = range(0, 17 * 60, 15)
            out += [day + pd.Timedelta(minutes=m) for m in mins]
    return pd.DatetimeIndex(out)


def season(idx, ny=2.5, london=1.4, asia=0.7, pm=1.1):
    m = (idx.hour * 60 + idx.minute).to_numpy()
    f = np.full(len(idx), asia)
    f[(m >= 3 * 60) & (m < 8 * 60)] = london
    f[(m >= 8 * 60) & (m < 12 * 60)] = ny
    f[(m >= 12 * 60) & (m < 17 * 60)] = pm
    return f


def synth_gold(weeks=8, seed=0, sig_k=0.0, sig_noise=0.0, base_sigma=0.0008,
               ny=2.5, price0=4000.0, regime=0.0, trend=0.0):
    """Returns (df, signal).  sig_k > 0 => drift per bar = sig_k * s_t * sigma_t."""
    rng = np.random.default_rng(seed)
    idx = gold_index(weeks)
    n = len(idx)
    f = season(idx, ny=ny)
    f = f / np.sqrt(np.mean(f ** 2))
    a, b = 0.06, 0.92
    w = (1 - a - b) * base_sigma ** 2
    sig2 = np.empty(n); eps = np.empty(n)
    sig2[0] = base_sigma ** 2
    z = rng.standard_t(5, n) / np.sqrt(5 / 3)
    # latent persistent signal in [-1, 1]
    s = np.empty(n); s[0] = 0.0
    sh = rng.normal(0, 1, n)
    for i in range(1, n):
        s[i] = 0.995 * s[i - 1] + 0.1 * sh[i]
    s = np.tanh(s)
    for i in range(n):
        if i > 0:
            sig2[i] = w + a * (eps[i - 1] / f[i - 1]) ** 2 + b * sig2[i - 1]
        eps[i] = np.sqrt(sig2[i]) * f[i] * z[i]
    if regime > 0:                                   # slow volatility regimes (harder than plain GARCH)
        blk = 700
        fac = np.exp(rng.normal(0, regime, n // blk + 2))
        reg = np.repeat(fac, blk)[:n]
        eps = eps * reg
        sig2 = sig2 * reg ** 2
    drift = sig_k * s * np.sqrt(sig2)
    r = eps + drift + trend
    # OHLC from 8 micro-steps
    micro = rng.normal(0, 1, (n, 8))
    micro = micro / np.sqrt(8) * (np.abs(r)[:, None] * 0 + np.sqrt(sig2 * f ** 2)[:, None])
    lc = np.log(price0) + np.cumsum(r)
    prev = np.r_[np.log(price0), lc[:-1]]
    path = np.cumsum(micro, axis=1)
    path = path - path[:, -1:] * (np.arange(1, 9)[None, :] / 8.0) + (lc - prev)[:, None] * (np.arange(1, 9)[None, :] / 8.0)
    full = prev[:, None] + path
    hi = np.exp(np.maximum(full.max(axis=1), np.maximum(prev, lc)))
    lo = np.exp(np.minimum(full.min(axis=1), np.minimum(prev, lc)))
    df = pd.DataFrame({"Open": np.exp(prev), "High": hi, "Low": lo, "Close": np.exp(lc),
                       "Volume": rng.integers(100, 3000, n).astype(float)}, index=idx)
    signal = pd.Series(100 * s + rng.normal(0, 100 * sig_noise, n) if sig_noise else 100 * s, index=idx)
    return df, signal


CFG = ForecastConfig(n_paths=2000, signal="none")


# -----------------------------------------------------------------------------
# tests
# -----------------------------------------------------------------------------
def test_future_index_follows_schedule():
    df, _ = synth_gold(6, seed=1)
    for cut in (len(df) - 1, len(df) - 60, len(df) - 200):
        sub = df.iloc[:cut + 1]
        fi = future_index(sub, 200, 15, True)
        assert len(fi) == 200 and fi.is_monotonic_increasing and fi.is_unique
        assert fi[0] > sub.index[-1]
        assert (fi.dayofweek != 5).all()                                # no Saturday
        mod = fi.hour * 60 + fi.minute
        assert not ((mod >= 17 * 60) & (mod < 18 * 60)).any()           # no maintenance break bars
        sun = fi[fi.dayofweek == 6]
        assert (sun.hour * 60 + sun.minute >= 18 * 60).all()            # Sunday opens 18:00
        fri = fi[fi.dayofweek == 4]
        assert (fri.hour * 60 + fri.minute < 17 * 60).all()             # Friday closes 17:00
    print("  ok future timestamps follow the Globex schedule (no Sat, no 17-18h break, Sun 18:00 open, Fri 17:00 close)")


def test_paths_are_valid_candles():
    df, _ = synth_gold(6, seed=2)
    res, why = run_forecast(df, None, CFG)
    assert res is not None, why
    assert res.C.shape == (2000, len(res.ts))
    for arr in (res.O, res.H, res.L, res.C):
        assert np.isfinite(arr).all() and (arr > 0).all()
    assert (res.H >= np.maximum(res.O, res.C) - 1e-9).all()
    assert (res.L <= np.minimum(res.O, res.C) + 1e-9).all()
    q = quantile_paths(res)
    for k in range(res.C.shape[1]):
        vals = [q[x][k] for x in (5, 25, 50, 75, 95)]
        assert vals == sorted(vals)
    print("  ok simulated candles are valid (H >= O,C >= L, positive) and quantiles are ordered")


def test_reproducible_and_seeded():
    df, _ = synth_gold(6, seed=3)
    m, _ = fit_model(df, None, CFG)
    a, b = simulate(m, CFG, seed=5), simulate(m, CFG, seed=5)
    c = simulate(m, CFG, seed=6)
    assert np.array_equal(a.C, b.C) and not np.array_equal(a.C, c.C)
    d1, _ = run_forecast(df, None, CFG); d2, _ = run_forecast(df, None, CFG)
    assert np.array_equal(d1.C, d2.C), "default seed must be stable for identical data (no flicker on rerun)"
    d3, _ = run_forecast(df.iloc[:-1], None, CFG)
    assert d3.seed != d1.seed
    print("  ok same data -> same forecast; a new bar -> a new draw")


def test_driftless_median_stays_put_and_cone_matches_vol():
    df, _ = synth_gold(8, seed=4)
    res, _ = run_forecast(df, None, ForecastConfig(n_paths=6000, signal="none"))
    s = summary(res)
    assert abs(s["median_move_pct"]) < 0.25 * res.sigma_h_pct, (s["median_move_pct"], res.sigma_h_pct)
    assert abs(s["p_up"] - 0.5) < 0.05
    # simulated std of the horizon return is within ~35% of the model's own sigma_h
    sim_sd = 100 * np.std(np.log(res.C[:, -1] / res.last_close))
    assert 0.65 < sim_sd / res.sigma_h_pct < 1.35, (sim_sd, res.sigma_h_pct)
    print(f"  ok driftless: median move {s['median_move_pct']:+.3f}%, P(up) {s['p_up']:.2f}, cone sd {sim_sd:.2f}% vs sigma_h {res.sigma_h_pct:.2f}%")


def test_historical_trend_is_not_extrapolated():
    """A strong trend in the history must NOT leak into a driftless forecast.
    Leaking the trend would shift the median by ~1.4 sigma_h; we require < 0.12 on every dataset."""
    shifts, ups = [], []
    for seed in (40, 41, 42, 43, 44):
        df, _ = synth_gold(8, seed=seed, trend=0.00008)               # ~ +0.3% per day, steadily
        assert df["Close"].iloc[-1] / df["Close"].iloc[0] > 1.1
        res, _ = run_forecast(df, None, ForecastConfig(n_paths=4000, signal="none"))
        s_ = summary(res)
        shifts.append(s_["median_move_pct"] / res.sigma_h_pct); ups.append(s_["p_up"])
        assert abs(shifts[-1]) < 0.12, (seed, shifts[-1])
        assert abs(s_["p_up"] - 0.5) < 0.06, (seed, s_["p_up"])
    print(f"  ok history rose >10% yet driftless median shift is {np.mean(shifts):+.3f} sigma_h on average (max {np.max(np.abs(shifts)):.3f}); P(up) {np.mean(ups):.2f}")


def test_cone_scales_with_volatility():
    lo, _ = synth_gold(8, seed=5, base_sigma=0.0005)
    hi, _ = synth_gold(8, seed=5, base_sigma=0.0015)
    a, _ = run_forecast(lo, None, CFG); b, _ = run_forecast(hi, None, CFG)
    sa = np.std(np.log(a.C[:, -1] / a.last_close)); sb = np.std(np.log(b.C[:, -1] / b.last_close))
    assert 2.0 < sb / sa < 4.2, sb / sa                         # true ratio is 3x
    print(f"  ok cone width follows volatility (true ratio 3.0, simulated {sb / sa:.2f})")


def test_new_york_session_is_simulated_more_volatile():
    """The seasonal volatility factor f(b) must carry the NY-session effect on its own (no time-of-day
    matched sampling), and the default settings must reproduce it too."""
    df, _ = synth_gold(8, seed=6, ny=3.0)
    out = {}
    for label, kw in (("seasonal factor only", dict(tod_match=48)),
                      ("default settings", dict(tod_match=2))):
        cfg = ForecastConfig(signal="none", horizon=96, n_paths=3000, **kw)
        m, _ = fit_model(df, None, cfg)
        res = simulate(m, cfg)
        prev = np.concatenate([np.full((res.C.shape[0], 1), res.last_close), res.C[:, :-1]], axis=1)
        ret = np.abs(np.log(res.C / prev))
        mod = (res.ts.hour * 60 + res.ts.minute)
        ratio = ret[:, (mod >= 8 * 60) & (mod < 12 * 60)].mean() / ret[:, (mod >= 18 * 60) | (mod < 3 * 60)].mean()
        assert ratio > 2.0, (label, ratio)                # truth is ~3.0/0.7 = 4.3x
        out[label] = ratio
    print("  ok NY-session bars simulated more volatile than Asia bars (truth ~4x): "
          + ", ".join(f"{k} {v:.1f}x" for k, v in out.items()))


def _pooled(seeds, **gen):
    c50, c90, pits, skill = [], [], [], []
    for sd in seeds:
        df, sg = synth_gold(14, seed=sd, **gen)
        rep, sm = walk_forward(df, None, ForecastConfig(signal="none"), n_paths=300, max_origins=60)
        c50.append(sm["coverage50"]); c90.append(sm["coverage90"]); pits += list(rep["pit"])
        skill.append(sm["skill_vs_naive"])
    return np.mean(c50), np.mean(c90), np.array(pits), np.mean(skill)


def test_volatility_clusters_inside_simulated_paths():
    """After a big simulated move, the next bars should tend to be volatile too (GARCH-style feedback)."""
    df, _ = synth_gold(8, seed=6)

    def acf1(**kw):
        cfg = ForecastConfig(signal="none", horizon=96, n_paths=3000, **kw)
        m, _ = fit_model(df, None, cfg)
        r = simulate(m, cfg, seed=3)
        prev = np.concatenate([np.full((r.C.shape[0], 1), r.last_close), r.C[:, :-1]], axis=1)
        f = np.sqrt(m.f2[(r.ts.hour * 60 + r.ts.minute) // 15])
        d2 = (np.log(r.C / prev) / f) ** 2
        return np.corrcoef(d2[:, :-1].ravel(), d2[:, 1:].ravel())[0, 1]
    base, off, strong = acf1(), acf1(garch_alpha=0.0), acf1(garch_alpha=0.15)
    assert base > off + 0.08, (base, off)
    assert strong > base + 0.04, (strong, base)           # responds monotonically to the feedback strength
    print(f"  ok volatility clustering: ACF1 of squared simulated returns {off:.2f} (feedback off) -> {base:.2f} (default) -> {strong:.2f} (strong)")


def test_calibration_walk_forward():
    c50, c90, pit, skill = _pooled((7, 17, 27, 37))
    assert 0.42 <= c50 <= 0.58, c50                       # nominal 50%
    assert 0.86 <= c90 <= 0.97, c90                       # nominal 90%  (slightly wide is the safe side)
    assert 0.26 <= pit.std() <= 0.32, pit.std()           # PIT spread of a calibrated forecast = 0.289
    assert abs(pit.mean() - 0.5) < 0.05, pit.mean()       # no systematic over/under-forecasting
    assert skill > 0.0, skill                             # seasonality-aware beats a plain random walk
    print(f"  ok calibration on a known process (240 origins): 50% cone {c50:.0%}, 90% cone {c90:.0%}, "
          f"PIT sd {pit.std():.3f} (ideal 0.289), skill vs naive {skill:+.1%}")


def test_calibration_survives_volatility_regimes():
    on = _pooled((3, 13, 23, 33), regime=0.45)
    assert 0.80 <= on[1] <= 0.97, on[1]
    c_off = []
    for sd in (3, 13, 23, 33):
        df, _ = synth_gold(14, seed=sd, regime=0.45)
        _, sm = walk_forward(df, None, ForecastConfig(signal="none", vol_uncertainty=False), n_paths=300, max_origins=60)
        c_off.append(sm["coverage90"])
    assert on[1] >= np.mean(c_off) - 0.005, (on[1], np.mean(c_off))      # vol uncertainty never hurts coverage
    print(f"  ok under volatility regime shifts the 90% cone still covers {on[1]:.0%} (without vol-uncertainty: {np.mean(c_off):.0%})")


def test_report_card_separates_real_edge_from_noise():
    df, sg = synth_gold(18, seed=21, sig_k=0.12)
    _, real = walk_forward(df, sg, ForecastConfig(signal="composite"), n_paths=300, max_origins=60)
    assert real["skill_vs_nodrift"] > 0 and real["skill_vs_nodrift_t"] > 1.5, real
    assert real["dir_hit_rate"] > 0.55, real
    sk = []
    for sd in (31, 32, 33, 34):
        d2, s2 = synth_gold(14, seed=sd, sig_k=0.0)
        _, r2 = walk_forward(d2, s2, ForecastConfig(signal="composite"), n_paths=300, max_origins=60)
        sk.append(r2["skill_vs_nodrift"])
    assert abs(np.mean(sk)) < 0.02, sk                       # a useless signal adds ~nothing (and does no harm)
    print(f"  ok report card: real edge -> skill {real['skill_vs_nodrift']:+.1%} (t {real['skill_vs_nodrift_t']:.1f}), "
          f"direction hits {real['dir_hit_rate']:.0%};  useless signal -> mean skill {np.mean(sk):+.2%}")


def test_detects_real_edge_and_tilts():
    df, sg = synth_gold(16, seed=8, sig_k=0.12)
    cfg = ForecastConfig(signal="composite", n_paths=2000)
    m, _ = fit_model(df, sg, cfg)
    assert m.edge.beta > 0 and m.edge.t > 2.0 and m.edge.weight > 0.3, m.edge
    # tilting the signal up moves the median up, down moves it down
    up = sg.copy(); up.iloc[-1] = 80.0
    dn = sg.copy(); dn.iloc[-1] = -80.0
    mu, _ = fit_model(df, up, cfg); md, _ = fit_model(df, dn, cfg)
    ru, rd = simulate(mu, cfg, seed=1), simulate(md, cfg, seed=1)
    assert np.median(ru.C[:, -1]) > ru.last_close > np.median(rd.C[:, -1]), (np.median(ru.C[:, -1]), np.median(rd.C[:, -1]))
    print(f"  ok real edge found (beta {m.edge.beta:.2f}, t {m.edge.t:.1f}, weight {m.edge.weight:.0%}); bullish signal tilts median up, bearish down")


def test_no_edge_means_no_drift():
    weights = []
    for seed in range(10, 22):
        df, sg = synth_gold(12, seed=seed, sig_k=0.0)           # signal is pure noise
        m, _ = fit_model(df, sg, ForecastConfig(signal="composite"))
        weights.append(m.edge.weight)
    zero = np.mean(np.array(weights) == 0.0)
    assert zero >= 0.7, weights                                    # noise signal is mostly ignored
    assert np.mean(weights) < 0.15, weights
    print(f"  ok pure-noise signal ignored in {zero:.0%} of 12 independent datasets (mean weight {np.mean(weights):.2f})")


def test_walk_forward_uses_no_future_signal():
    df, sg = synth_gold(10, seed=9, sig_k=0.1)
    cfg = ForecastConfig(signal="composite")
    rep1, _ = walk_forward(df, sg, cfg, n_paths=200, max_origins=8)
    # corrupt the signal AFTER the last origin's information set is irrelevant -> corrupt strictly after each origin:
    # build a signal that equals the real one up to the 4th origin and is garbage afterwards
    origin4 = rep1["origin"].iloc[3]
    bad = sg.copy()
    bad.loc[bad.index > origin4] = np.random.default_rng(0).normal(0, 100, int((bad.index > origin4).sum()))
    rep2, _ = walk_forward(df, bad, cfg, n_paths=200, max_origins=8)
    k = 4
    assert np.allclose(rep1["median_pct"].iloc[:k], rep2["median_pct"].iloc[:k]), "forecast used signal values from the future"
    assert np.allclose(rep1["crps_model"].iloc[:k], rep2["crps_model"].iloc[:k])
    print("  ok walk-forward origins are unaffected by corrupting the signal after them (no look-ahead)")


def test_walk_forward_uses_no_future_prices():
    df, sg = synth_gold(10, seed=14, sig_k=0.1)
    cfg = ForecastConfig(signal="composite")
    rep1, _ = walk_forward(df, sg, cfg, n_paths=200, max_origins=8)
    origin4 = rep1["origin"].iloc[3]
    bad = df.copy()
    after = bad.index > origin4
    fac = np.exp(np.cumsum(np.random.default_rng(1).normal(0, 0.02, int(after.sum()))))
    for col in ("Open", "High", "Low", "Close"):
        bad.loc[after, col] = bad.loc[after, col].to_numpy() * fac
    rep2, _ = walk_forward(bad, sg, cfg, n_paths=200, max_origins=8)
    k = 4
    for col in ("median_pct", "drift_pct", "edge_w"):                 # forecast-side numbers only
        assert np.allclose(rep1[col].iloc[:k], rep2[col].iloc[:k]), col
    assert not np.allclose(rep1["realized_pct"].iloc[k:], rep2["realized_pct"].iloc[k:])   # sanity: corruption is real
    print("  ok walk-forward forecasts are unaffected by corrupting PRICES after each origin (no look-ahead)")


def _mk(H_, L_, C_, ts=None):
    H_, L_, C_ = (np.array(x, float) for x in (H_, L_, C_))
    n, h = C_.shape
    ts = pd.date_range("2026-03-02 09:00", periods=h, freq="15min")
    return ForecastResult(ts=ts, O=C_, H=H_, L=L_, C=C_, last_close=100.0, last_ts=ts[0],
                          edge=EdgeStats("none"), sigma_bar_pct=0.1, sigma_h_pct=0.5, seed=1,
                          cfg=ForecastConfig(n_paths=n))


def test_plan_outcomes_logic():
    # LONG: entry 99, stop 97 (risk 2), T1 105 (3R). bars = 4
    plan = {"side": "LONG", "entry": 99.0, "stop": 97.0, "t1": (105.0, 3.0, "x")}
    #            A: fills, then target     B: fills, then stop    C: stop+target same bar -> stop
    #            D: fills, nothing (timeout) E: never fills        F: stop on the FILL bar
    #            G: wide bar fills AND touches T1 on the same bar -> target needs a LATER bar -> timeout
    H_ = [[100, 100, 106, 106], [100, 100, 100, 100], [100, 100, 106, 106], [100, 100, 100, 100], [102, 103, 103, 103], [100, 100, 100, 100], [106, 100, 100, 100]]
    L_ = [[98.5, 99, 100, 100], [98.5, 98, 96, 96], [98.5, 99, 96, 96], [98.5, 98.5, 98.5, 98.5], [101, 101, 101, 101], [96, 98, 98, 98], [98.5, 99, 99, 99]]
    C_ = [[99.5, 99.5, 105, 105], [99, 98, 97, 97], [99, 99, 100, 100], [99.2, 99.2, 99.2, 101], [102, 102, 102, 102], [98, 98, 98, 98], [100, 100, 100, 100]]
    res = _mk(H_, L_, C_)
    o = plan_outcomes(res, plan)
    assert abs(o["p_fill"] - 6 / 7) < 1e-9, o                    # E never fills
    assert abs(o["p_t1"] - 1 / 7) < 1e-9, o                      # only A
    assert abs(o["p_stop"] - 3 / 7) < 1e-9, o                    # B, C (same-bar -> stop), F
    assert abs(o["p_timeout"] - 2 / 7) < 1e-9, o                 # D, G (target on the fill bar does not count)
    exp_R = (3.0 + (-1.0) + (-1.0) + (101 - 99) / 2.0 + (-1.0) + (100 - 99) / 2.0) / 6
    assert abs(o["exp_R_given_fill"] - exp_R) < 1e-9, (o, exp_R)
    # SHORT mirror
    plan_s = {"side": "SHORT", "entry": 101.0, "stop": 103.0, "t1": (95.0, 3.0, "x")}
    mir = lambda a: [[200 - v for v in row] for row in a]
    res_s = _mk(mir(L_), mir(H_), mir(C_))
    o2 = plan_outcomes(res_s, plan_s)
    assert all(abs(o[k] - o2[k]) < 1e-9 for k in ("p_fill", "p_t1", "p_stop", "p_timeout", "exp_R_given_fill")), (o, o2)
    print("  ok plan outcomes: fill / target / stop / same-bar-stop / timeout / no-fill, LONG and mirrored SHORT")


def test_touch_probs_and_scenarios():
    res = _mk([[101, 102], [100, 100], [103, 104]], [[99, 99], [98, 98], [99, 99]],
              [[100, 101], [99, 99], [102, 103]])
    z = pd.DataFrame({"price": [103.5, 97.0], "lo": [103.0, 96.5], "hi": [104.0, 97.5],
                      "role": ["Target", "Support"], "sources": ["a", "b"]})
    tp = touch_probs(res, z)
    assert abs(tp["p_touch"].iloc[0] - 1 / 3) < 1e-9 and tp["p_touch"].iloc[1] == 0.0, tp
    r2, _ = run_forecast(synth_gold(6, seed=11)[0], None, CFG)
    for sc in ("median", "bull", "bear"):
        i = pick_path(r2, sc)
        assert 0 <= i < r2.C.shape[0]
    fin = lambda sc: r2.C[pick_path(r2, sc), -1]
    assert fin("bear") < fin("median") < fin("bull")
    assert pick_path(r2, "none") is None
    # the drawn path must END near its scenario's quantile AND have typical volatility (not the quietest path)
    from forecast import path_rv
    rv = path_rv(r2)
    rank = lambda i: (r2.C[:, -1] < r2.C[i, -1]).mean()
    for sc, qq in (("median", 0.5), ("bull", 0.75), ("bear", 0.25)):
        i = pick_path(r2, sc)
        assert abs(rank(i) - qq) <= 0.09, (sc, rank(i))
        assert 0.8 < rv[i] / np.median(rv) < 1.25, (sc, rv[i] / np.median(rv))
    # tiny ensembles still work
    small, _ = run_forecast(synth_gold(6, seed=11)[0], None, ForecastConfig(n_paths=20, signal="none"))
    assert 0 <= pick_path(small, "median") < 20
    print("  ok zone-touch probabilities; bull / median / bear scenario paths are ordered")


def test_degradation():
    df, sg = synth_gold(6, seed=12)
    assert run_forecast(df.iloc[:100], None, CFG)[0] is None                 # too short
    r, _ = run_forecast(df[["Close"]], None, CFG)                           # Close-only still works
    assert r is not None and (r.H >= r.L).all()
    r, _ = run_forecast(df.drop(columns=["Volume"]), sg, ForecastConfig(signal="composite"))
    assert r is not None
    daily = df["Close"].resample("1D").last().dropna()
    dd = pd.DataFrame({"Open": daily.shift(1).fillna(daily.iloc[0]), "High": daily * 1.004, "Low": daily * 0.996, "Close": daily})
    big = pd.concat([dd] * 1)                                                # only ~40 daily bars -> too short
    assert run_forecast(big, None, CFG)[0] is None
    dly, _ = synth_gold(30, seed=13)
    d2 = dly.resample("1D").agg({"Open": "first", "High": "max", "Low": "min", "Close": "last"}).dropna()
    d2 = pd.concat([d2.iloc[:1]] * 0 + [d2])
    d2 = d2.iloc[:300] if len(d2) >= 300 else d2
    rr, why = run_forecast(pd.concat([d2, d2.shift(7, freq="D")]).sort_index().loc[~pd.concat([d2, d2.shift(7, freq="D")]).sort_index().index.duplicated()],
                           None, ForecastConfig(signal="none", min_history=100))
    print("  ok degradation: too-short history refused with a reason, Close-only and no-volume data still forecast")


def test_crps_matches_definition():
    rng = np.random.default_rng(0)
    ens = rng.normal(0, 1, 400); y = 0.3
    brute = np.mean(np.abs(ens - y)) - 0.5 * np.mean(np.abs(ens[:, None] - ens[None, :]))
    assert abs(_crps(ens, y) - brute) < 1e-9
    print("  ok CRPS implementation matches its definition")


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            print(name)
            fn()
    print("ALL FORECAST TESTS PASSED")

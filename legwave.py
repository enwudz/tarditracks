"""
legwave.py — interleg coordination coordinates for any number of legs.

Generalises gaitwave.py (tardigrades) to bipeds, quadrupeds, hexapods, octopods and
myriapods, so that strides from different body plans land on the same axes.

Body plan
---------
Every leg has a side (0 = left, 1 = right) and a segment index s counted from the
REAR (s = 0 is the hindmost pair in the wave fit). Legs can be left out of the wave
fit (e.g. tardigrade leg 4, which steps on its own rhythm) but are still phased.

    plan = BodyPlan.pairs(3)                    # hexapod, legs L1..L3 / R1..R3
    plan = BodyPlan.pairs(4, exclude_rear=1)    # tardigrade: leg 4 not in the fit
    plan = BodyPlan.quadruped()                 # LF RF LH RH
    plan = BodyPlan.biped()                     # L R
    plan = BodyPlan.pairs(21)                   # centipede

Leg numbering for .pairs(n): 1 = most anterior (insect / tardigrade convention).

Step table (one row per step) — the only input
-----------------------------------------------
    clip    recording / trial id
    animal  individual id (optional; defaults to clip)
    leg     leg id matching the body plan
    down    stance onset  (touchdown, footfall)
    up      swing onset   (liftoff)
    speed   optional, body lengths per second
Use `standardize()` to rename columns from any source; `from_step_timing()` reads the
tardigrade `step_timing` tab directly. Either `down` or `up` may be missing if you only
have one event type (then duty is NaN and only that event can be phased).

Coordinates
-----------
At each onset of the reference legs, every leg's phase is read off (its phase rises
linearly from 0 to 1 between consecutive events), giving one relative-phase vector per
half-stride. A travelling wave is fitted to the legs in the fit:

    theta(leg) = phi0 + a * s + c * side      (mod 1)

    a  ipsilateral lag: how much later the next-anterior leg on the same side
       starts (fraction of the cycle). a < 0.5: wave runs rear-to-front (insects,
       tardigrades, centipedes, mammal lateral-sequence walk). a > 0.5: front-to-back.
       A wave spans 1/a segments (legs per side per wave, if a < 0.5).
    c  contralateral offset: right after left in the same segment.
    R  fit quality: mean resultant length of the residuals (1 = perfect wave).

These two numbers mean the same thing for any number of segments, which is what
makes them comparable across body plans. With one segment (bipeds) only c exists.
Patterns that a single wave cannot express (rotary vs transverse gallop, a segment
pair out of step with the others) show up as low R and in the per-segment and
per-pair offsets from `pairwise_offsets()` and `segment_offsets()`.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

# ------------------------------------------------------------------ body plans


@dataclass
class BodyPlan:
    name: str
    legs: dict                      # leg id -> (side, segment from rear)
    fit_legs: list = field(default_factory=list)
    ref_legs: tuple = ()

    @property
    def all_legs(self):
        return list(self.legs)

    @property
    def n_segments(self):
        return len({self.legs[l][1] for l in self.fit_legs})

    def seg(self, leg):
        return self.legs[leg][1]

    def side(self, leg):
        return self.legs[leg][0]

    def neighbours(self, legs=None):
        """Ipsilateral (posterior, anterior) and contralateral (left, right) pairs."""
        legs = legs or self.fit_legs
        by = {(self.side(l), self.seg(l)): l for l in legs}
        ipsi = [(by[(sd, s)], by[(sd, s + 1)]) for (sd, s) in by if (sd, s + 1) in by]
        contra = [(by[(0, s)], by[(1, s)]) for (sd, s) in by if sd == 0 and (1, s) in by]
        return sorted(ipsi), sorted(contra)

    # ---- factories
    @classmethod
    def pairs(cls, n, exclude_rear=0, name=None, prefix=("L", "R")):
        """n leg pairs numbered 1 (front) .. n (rear). exclude_rear drops the last pairs
        from the wave fit (tardigrade: exclude_rear=1)."""
        legs = {}
        for k in range(1, n + 1):
            for sd, p in enumerate(prefix):
                legs[f"{p}{k}"] = (sd, n - k)
        nfit = n - exclude_rear
        # renumber segments so the rearmost fitted pair is 0
        legs = {l: (sd, s - exclude_rear) for l, (sd, s) in legs.items()}
        fit = [l for l in legs if legs[l][1] >= 0]
        mid = (nfit + 1) // 2 if nfit > 1 else 1          # a middle pair as reference
        refs = (f"{prefix[0]}{mid}", f"{prefix[1]}{mid}")
        return cls(name or f"{2 * n}-legged", legs, fit, refs)

    @classmethod
    def biped(cls):
        return cls("biped", {"L": (0, 0), "R": (1, 0)}, ["L", "R"], ("L", "R"))

    @classmethod
    def quadruped(cls):
        legs = {"LF": (0, 1), "RF": (1, 1), "LH": (0, 0), "RH": (1, 0)}
        return cls("quadruped", legs, list(legs), ("LH", "RH"))

    @classmethod
    def tardigrade(cls):
        return cls.pairs(4, exclude_rear=1, name="tardigrade")


# ------------------------------------------------------------------ input


def standardize(df, clip, leg, down=None, up=None, animal=None, speed=None,
                body_length=None, speed_is_bl=False, extra=()):
    """Rename columns of any step table to the internal format.
    speed is converted to body lengths/s if body_length is given."""
    out = pd.DataFrame({"clip": df[clip].astype(str), "leg": df[leg].astype(str)})
    out["animal"] = df[animal].astype(str) if animal else out["clip"]
    out["down"] = df[down].astype(float) if down else np.nan
    out["up"] = df[up].astype(float) if up else np.nan
    if speed:
        v = df[speed].astype(float)
        out["speed"] = v / df[body_length].astype(float) if (body_length and not speed_is_bl) else v
    else:
        out["speed"] = np.nan
    for c in extra:
        out[c] = df[c].values
    return add_step_measures(out)


def from_step_timing(df):
    """The `step_timing` tab of the tardigrade workbooks."""
    return standardize(df, clip="clip", leg="legID", down="DownTime", up="UpTime",
                       animal="uniq_id", speed="speed_during_step",
                       body_length="average_tardigrade_length", extra=("treatment",))


def add_step_measures(steps):
    """Per step (row = one stance onset): cycle = to the next stance onset of the same
    leg; stance = to the first swing onset after it; swing = cycle - stance; duty.
    Rows are re-paired by time, so it does not matter whether the source table lists
    up before down or down before up. With swing onsets only, cycle is swing to swing."""
    steps = steps.sort_values(["clip", "leg", "down", "up"]).reset_index(drop=True)
    steps["cycle"] = np.nan
    steps["stance"] = np.nan
    for (_, _), g in steps.groupby(["clip", "leg"], sort=False):
        i = g.index
        dn, up = g["down"].values, g["up"].values
        if np.isfinite(dn).all() and len(dn) > 1:
            order = np.argsort(dn)
            i, dn = i[order], dn[order]
            steps.loc[i[:-1], "cycle"] = np.diff(dn)
            ups = np.sort(up[np.isfinite(up)])
            if len(ups):
                k = np.searchsorted(ups, dn, side="left")
                nxt_up = np.where(k < len(ups), ups[np.minimum(k, len(ups) - 1)], np.nan)
                nxt_dn = np.r_[dn[1:], np.inf]
                steps.loc[i, "stance"] = np.where(nxt_up < nxt_dn, nxt_up - dn, np.nan)
        elif np.isfinite(up).all() and len(up) > 1:
            order = np.argsort(up)
            steps.loc[i[order][:-1], "cycle"] = np.diff(up[order])
    steps["swing"] = steps["cycle"] - steps["stance"]
    steps["duty"] = steps["stance"] / steps["cycle"]
    return steps


def circ_mean(x):
    """Circular mean of values in cycles (0-1), NaNs ignored."""
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    return (np.angle(np.mean(np.exp(2j * np.pi * x))) / (2 * np.pi)) % 1 if len(x) else np.nan


def circ_R(x):
    """Concentration (mean resultant length) of values in cycles."""
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    return np.abs(np.mean(np.exp(2j * np.pi * x))) if len(x) else np.nan


# ------------------------------------------------------------------ phases


def _phase(onsets, t, max_gap):
    """Phase (0-1) at times t from sorted onset times; NaN outside / across gaps."""
    t = np.atleast_1d(t)
    i = np.searchsorted(onsets, t, side="right") - 1
    ok = (i >= 0) & (i + 1 < len(onsets))
    ph = np.full(t.shape, np.nan)
    j = i[ok]
    t0, t1 = onsets[j], onsets[j + 1]
    p = (t[ok] - t0) / (t1 - t0)
    p[(t1 - t0) > max_gap] = np.nan
    ph[ok] = p
    return ph


def sample_phases(steps, plan, event="up", ref_legs=None, max_gap_factor=2.0):
    """One row per reference-leg event: theta_<leg> = how far (in cycles) each leg's
    last event lies before the reference event, so theta = 0 means simultaneous and
    theta = 0.25 means a quarter cycle later in the wave."""
    ref_legs = ref_legs or plan.ref_legs
    col = event
    rows = []
    for clip, d in steps.groupby("clip", sort=False):
        on = {l: np.sort(g[col].dropna().values) for l, g in d.groupby("leg")}
        cyc = d["cycle"].median()
        if not np.isfinite(cyc):
            continue
        gap = max_gap_factor * cyc
        for ref in ref_legs:
            if ref not in on:
                continue
            r = d[d.leg == ref].dropna(subset=[col]).sort_values(col)
            t = r[col].values
            rec = pd.DataFrame({"clip": clip, "animal": r["animal"].values, "ref": ref,
                                "t": t, "cycle": r["cycle"].values, "speed": r["speed"].values})
            ref_ph = _phase(on[ref], t, gap)   # 0 at the reference event itself
            for leg in plan.all_legs:
                if leg in on:
                    p = _phase(on[leg], t, gap)
                    # leg's last event was p cycles ago -> it sits at -p relative to ref
                    rec["theta_" + leg] = (-p) % 1.0
                    rec.loc[~np.isfinite(p) | ~np.isfinite(ref_ph), "theta_" + leg] = np.nan
                else:
                    rec["theta_" + leg] = np.nan
            # duty of steps in progress at t (fit legs only)
            dd = d[d.leg.isin(plan.fit_legs)].dropna(subset=["down", "cycle", "duty"])
            if len(dd):
                live = (dd["down"].values[None, :] <= t[:, None]) & \
                       (dd["down"].values[None, :] + dd["cycle"].values[None, :] > t[:, None])
                du = np.where(live, dd["duty"].values[None, :], np.nan)
                with np.errstate(all="ignore"):
                    import warnings
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore", RuntimeWarning)
                        rec["duty"] = np.nanmean(du, axis=1)
            else:
                rec["duty"] = np.nan
            rows.append(rec)
    if not rows:
        return pd.DataFrame()
    out = pd.concat(rows, ignore_index=True)
    out["stride_freq"] = 1.0 / out["cycle"]
    out["rel_stride_len"] = out["speed"] * out["cycle"]
    return out


# ------------------------------------------------------------------ wave fit


def fit_wave(theta, plan, legs=None, grid=0.01, refine=True):
    """Fit theta = phi0 + a*s + c*side (mod 1) row by row.
    Returns dict of arrays a, c, phi0, R. One segment: a is NaN, only c is fitted."""
    legs = legs or plan.fit_legs
    theta = np.asarray(theta, float)
    s = np.array([plan.seg(l) for l in legs], float)
    side = np.array([plan.side(l) for l in legs], float)
    one_seg = len(set(s)) == 1
    g = np.arange(0, 1, grid)
    if one_seg:
        A, C = np.zeros_like(g), g
    else:
        A, C = (m.ravel() for m in np.meshgrid(g, g, indexing="ij"))
    pred_e = np.exp(-2j * np.pi * (A[:, None] * s[None, :] + C[:, None] * side[None, :]))
    N = len(theta)
    a, c, phi0, R = (np.full(N, np.nan) for _ in range(4))
    ok = np.all(np.isfinite(theta), axis=1)
    th_e = np.exp(2j * np.pi * np.where(ok[:, None], theta, 0))
    idx = np.where(ok)[0]
    for k in range(0, len(idx), 500):
        ii = idx[k:k + 500]
        z = th_e[ii] @ pred_e.T / len(legs)
        best = np.abs(z).argmax(1)
        a[ii], c[ii] = A[best], C[best]
    if refine and len(idx):
        from scipy.optimize import minimize
        for i in idx:
            if one_seg:
                f = lambda p: -np.abs(np.mean(th_e[i] * np.exp(-2j * np.pi * p[0] * side)))
                c[i] = minimize(f, [c[i]], method="Nelder-Mead", options={"xatol": 1e-4}).x[0] % 1
            else:
                f = lambda p: -np.abs(np.mean(th_e[i] * np.exp(-2j * np.pi * (p[0] * s + p[1] * side))))
                a[i], c[i] = minimize(f, [a[i], c[i]], method="Nelder-Mead",
                                      options={"xatol": 1e-4, "fatol": 1e-7}).x % 1
    aa = np.where(np.isfinite(a), a, 0)
    z = np.mean(np.where(ok[:, None], th_e, np.nan) *
                np.exp(-2j * np.pi * (aa[:, None] * s + np.nan_to_num(c)[:, None] * side)), axis=1)
    R = np.abs(z)
    phi0 = (np.angle(z) / (2 * np.pi)) % 1
    R[~ok] = np.nan; phi0[~ok] = np.nan
    if one_seg:
        a[:] = np.nan
    return {"a": a, "c": c, "phi0": phi0, "R": R}


def add_wave_coordinates(samples, plan):
    th = samples[["theta_" + l for l in plan.fit_legs]].values
    w = fit_wave(th, plan)
    out = samples.copy()
    out["ipsi_lag"], out["contra_offset"], out["wave_R"] = w["a"], w["c"], w["R"]
    out["contra_fold"] = np.minimum(w["c"], 1 - w["c"])        # left/right mirror folded
    a = w["a"]
    tol = 0.04
    out["wave_dir"] = np.select(
        [np.isnan(a), np.minimum(a, 1 - a) < tol, np.abs(a - 0.5) < tol, a < 0.5],
        ["", "in phase (no wave)", "alternating", "rear-to-front"], "front-to-back")
    with np.errstate(divide="ignore"):
        out["segments_per_wave"] = 1.0 / np.minimum(a, 1 - a)
    # legs outside the fit: offset from the nearest fitted leg on the same side
    for l in set(plan.all_legs) - set(plan.fit_legs):
        sd = plan.side(l)
        near = min((x for x in plan.fit_legs if plan.side(x) == sd),
                   key=lambda x: abs(plan.seg(x) - plan.seg(l)))
        out[f"{l}_vs_{near}"] = (out["theta_" + l] - out["theta_" + near]) % 1
    out["n_segments"] = plan.n_segments
    out["plan"] = plan.name
    return out


def segment_offsets(samples, plan):
    """Per-segment contralateral offset and per-side ipsilateral lags from one stride's
    theta vector — the parts a single wave averages over (e.g. rotary vs transverse
    gallop: front and hind contralateral offsets differ in sign)."""
    ipsi, contra = plan.neighbours()
    out = pd.DataFrame(index=samples.index)
    for p, q in ipsi:
        out[f"ipsi_{p}_{q}"] = (samples["theta_" + q] - samples["theta_" + p]) % 1
    for l, r in contra:
        out[f"contra_{l}_{r}"] = (samples["theta_" + r] - samples["theta_" + l]) % 1
    return out


def circ_features(samples, plan):
    """cos/sin of neighbour phase differences: reference-free features for PCA/UMAP
    within one body plan."""
    seg = segment_offsets(samples, plan)
    cols = {}
    for k in seg:
        cols["cos_" + k] = np.cos(2 * np.pi * seg[k])
        cols["sin_" + k] = np.sin(2 * np.pi * seg[k])
    return pd.DataFrame(cols, index=samples.index)


def common_features(samples):
    """Features with the same meaning for every body plan (for pooled embeddings):
    the wave coordinates on the torus, fit quality and duty factor."""
    a = samples["ipsi_lag"].fillna(0)            # bipeds: a undefined -> 0 (cos=1)
    c = samples["contra_offset"]
    return pd.DataFrame({
        "cos_a": np.cos(2 * np.pi * a), "sin_a": np.sin(2 * np.pi * a),
        "cos_c": np.cos(2 * np.pi * c), "sin_c": np.sin(2 * np.pi * c),
        "wave_R": samples["wave_R"], "duty": samples["duty"]}, index=samples.index)


# ------------------------------------------------------------------ landmarks

LANDMARKS = {  # (a, c): meaning depends only on the wave, not on leg number
    "alternating (tripod / trot / diagonal tetrapod)": (0.5, 0.5),
    "tetrapod / lateral-sequence walk": (1 / 3, 1 / 3),
    "tetrapod (mirror)": (1 / 3, 2 / 3),
    "pace (same-side legs together)": (0.0, 0.5),
    "bound / 'gallop' (pairs together)": (0.5, 0.0),
    "pronk (all together)": (0.0, 0.0),
    "wave (one leg at a time, hexapod)": (1 / 6, 0.5),
}


def named_gaits(plan_name):
    """Idealised (a, c, duty) for common gaits of each body plan."""
    return {
        "biped": {"walk": (np.nan, .5, .62), "run": (np.nan, .5, .35), "hop": (np.nan, 0, .3),
                  "skip": (np.nan, .3, .4)},
        "quadruped": {"walk (lateral seq.)": (.25, .5, .65), "diagonal-seq. walk": (.75, .5, .6),
                      "tölt": (.25, .5, .45), "trot": (.5, .5, .42), "pace": (0, .5, .4),
                      "bound": (.5, 0, .3), "pronk": (0, 0, .3)},
        "6-legged": {"tripod": (.5, .5, .5), "tetrapod": (1 / 3, 1 / 3, .67),
                     "tetrapod (mirror)": (1 / 3, 2 / 3, .67), "wave": (1 / 6, .5, .83)},
        "tardigrade": {"tripod": (.5, .5, .5), "tetrapod": (1 / 3, 1 / 3, .67),
                       "tetrapod (mirror)": (1 / 3, 2 / 3, .67), "wave": (1 / 6, .5, .83),
                       "'gallop'": (1 / 3, 0, .67)},
        "8-legged": {"alternating tetrapod": (.5, .5, .55), "metachronal (1/4)": (.25, .5, .7)},
    }.get(plan_name, {})


# ------------------------------------------------------------------ pairwise (direct)


def pairwise_offsets(steps, plan, event="up", max_cycles=1.0):
    """Direct neighbour offsets from measured events (Anderson et al. 2024 style),
    for every ipsilateral and contralateral neighbour pair of the plan.
    phi = (next event of the 2nd leg at or after this event of the 1st leg - t) / cycle
    of the 1st leg. Ipsilateral pairs are (posterior, anterior); contra (left, right)."""
    ipsi, contra = plan.neighbours()
    on = {(c, l): np.sort(g[event].dropna().values) for (c, l), g in steps.groupby(["clip", "leg"])}
    rows = []
    for kind, pairs in (("ipsi", ipsi), ("contra", contra)):
        for p, q in pairs:
            d = steps[steps.leg == p].dropna(subset=[event, "cycle"])
            for clip, g in d.groupby("clip"):
                oq = on.get((clip, q))
                if oq is None or not len(oq):
                    continue
                t = g[event].values
                k = np.searchsorted(oq, t, side="left")
                ok = k < len(oq)
                nxt = np.where(ok, oq[np.minimum(k, len(oq) - 1)], np.nan)
                phi = (nxt - t) / g["cycle"].values
                rows.append(pd.DataFrame({"clip": clip, "animal": g["animal"].values, "kind": kind,
                                          "pair": f"{p}-{q}", "t": t, "speed": g["speed"].values,
                                          "phi": phi}))
    d = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
    return d[d.phi.between(0, max_cycles)].reset_index(drop=True)


# ------------------------------------------------------------------ disruption


def _lock(on_ref, on_other, gap):
    n = bad = 0
    ph, idx = [], []
    for i, (t0, t1) in enumerate(zip(on_ref[:-1], on_ref[1:])):
        if t1 - t0 > gap:
            continue
        inside = on_other[(on_other >= t0) & (on_other < t1)]
        n += 1
        bad += len(inside) != 1
        if len(inside) == 1:
            ph.append((inside[0] - t0) / (t1 - t0)); idx.append(i)
    ph, idx = np.array(ph), np.array(idx)
    drift = []
    if len(ph) > 1:
        keep = np.diff(idx) == 1
        drift = list(np.abs(((np.diff(ph) + .5) % 1) - .5)[keep])
    return n, bad, drift


def disruption_metrics(steps, plan, samples=None, event="up", max_gap_factor=2.0):
    """Per animal: analysable fraction, step-period CV, pause / long-swing fractions,
    1:1 lock failures and phase drift for ipsilateral and contralateral neighbours,
    and for legs outside the wave fit relative to their nearest fitted neighbour."""
    if samples is None:
        samples = sample_phases(steps, plan, event=event)
    full = samples[[f"theta_{l}" for l in plan.fit_legs]].notna().all(axis=1)
    analysable = full.groupby(samples["animal"]).mean()
    ipsi, contra = plan.neighbours()
    extra = []
    for l in set(plan.all_legs) - set(plan.fit_legs):
        near = min((x for x in plan.fit_legs if plan.side(x) == plan.side(l)),
                   key=lambda x: abs(plan.seg(x) - plan.seg(l)))
        extra.append((l, near))
    rows = []
    for uid, s in steps.groupby("animal"):
        acc = {k: [0, 0, []] for k in ("ipsi", "contra", "extra")}
        cv_fit, cv_extra = [], []
        fit = s[s.leg.isin(plan.fit_legs)]
        med_st, med_sw = fit.stance.median(), fit.swing.median()
        for clip, c in s.groupby("clip"):
            on = {l: np.sort(g[event].dropna().values) for l, g in c.groupby("leg")}
            gap = max_gap_factor * c["cycle"].median()
            for l, g in c.groupby("leg"):
                cy = g["cycle"].dropna()
                if len(cy) >= 2:
                    (cv_fit if l in plan.fit_legs else cv_extra).append(cy.std() / cy.mean())
            for kind, pairs in (("ipsi", ipsi), ("contra", contra), ("extra", extra)):
                for p, q in pairs:
                    if p in on and q in on:
                        n, b, dr = _lock(on[p], on[q], gap)
                        acc[kind][0] += n; acc[kind][1] += b; acc[kind][2] += dr
        rec = {"animal": uid, "n_steps": len(s), "speed": s["speed"].median(),
               "analysable_frac": analysable.get(uid, np.nan),
               "step_cv": np.mean(cv_fit) if cv_fit else np.nan,
               "step_cv_extra": np.mean(cv_extra) if cv_extra else np.nan,
               "pause_frac": (fit.stance > 2 * med_st).mean() if np.isfinite(med_st) else np.nan,
               "swing_outlier_frac": (fit.swing > 2 * med_sw).mean() if np.isfinite(med_sw) else np.nan}
        for k, (n, b, dr) in acc.items():
            rec[f"lock_fail_{k}"] = b / n if n else np.nan
            rec[f"drift_{k}"] = np.mean(dr) if dr else np.nan
        rows.append(rec)
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ frame-by-frame


def frame_phases(steps, plan, dt=None, event="up", max_gap_factor=2.0):
    """Phase of every leg at evenly spaced times (DeAngelis-style ring manifold).
    Rows with any leg missing are dropped."""
    rows = []
    for clip, d in steps.groupby("clip", sort=False):
        on = {l: np.sort(g[event].dropna().values) for l, g in d.groupby("leg")}
        if not all(l in on and len(on[l]) > 1 for l in plan.fit_legs):
            continue
        cyc = d["cycle"].median()
        step = dt or cyc / 20
        t0 = max(on[l][0] for l in plan.fit_legs)
        t1 = min(on[l][-1] for l in plan.fit_legs)
        t = np.arange(t0, t1, step)
        rec = pd.DataFrame({"clip": clip, "t": t})
        for l in plan.all_legs:
            rec["ph_" + l] = _phase(on[l], t, max_gap_factor * cyc) if l in on else np.nan
        rows.append(rec.dropna(subset=["ph_" + l for l in plan.fit_legs]))
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def ring_embedding(frames, plan, n_components=3):
    """PCA of cos/sin of each fitted leg's phase. A coordinated gait traces a ring;
    the ring's shape encodes the phase pattern."""
    from sklearn.decomposition import PCA
    ph = frames[["ph_" + l for l in plan.fit_legs]].values * 2 * np.pi
    X = np.hstack([np.cos(ph), np.sin(ph)])
    pca = PCA(n_components).fit(X)
    return pca.transform(X), pca


# ------------------------------------------------------------------ simulation


def simulate(plan, a, c, duty=0.6, period=1.0, n_cycles=30, phase_sd=0.0,
             per_leg=None, freq_mismatch=None, p_extra=0.0, p_skip=0.0, speed=np.nan,
             clip="sim", animal=None, seed=0):
    """Synthetic step table for a body plan following the wave (a, c).
    per_leg: {leg: theta} overrides the wave for chosen legs (or all legs);
    freq_mismatch: {leg: fraction} makes that leg step faster (drift, no locking);
    p_extra / p_skip: probability of inserting an extra step / dropping a step."""
    rng = np.random.default_rng(seed)
    rows = []
    for l in plan.all_legs:
        th = (per_leg or {}).get(l, a * plan.seg(l) + c * plan.side(l)
                                 if np.isfinite(a) else c * plan.side(l))
        T = period / (1 + (freq_mismatch or {}).get(l, 0.0))
        k = np.arange(int(n_cycles * period / T))
        ups = (th + k) * T + rng.normal(0, phase_sd * T, len(k))
        if p_skip:
            ups = ups[rng.random(len(ups)) >= p_skip]
        if p_extra:
            add = rng.random(len(ups)) < p_extra
            ups = np.sort(np.r_[ups, ups[add] + T * rng.uniform(0.3, 0.7, add.sum())])
        downs = ups + (1 - duty) * T          # touchdown ends the swing
        for u, dn in zip(ups, downs):
            rows.append({"clip": clip, "animal": animal or clip, "leg": l,
                         "down": dn, "up": u, "speed": speed})
    st = pd.DataFrame(rows)
    st = st[st.down < st.up.max()]
    return add_step_measures(st)


def analyse(steps, plan, event="up"):
    """sample_phases + wave coordinates + per-segment offsets in one call."""
    s = sample_phases(steps, plan, event=event)
    if s.empty:
        return s
    s = add_wave_coordinates(s, plan)
    return pd.concat([s, segment_offsets(s, plan)], axis=1)

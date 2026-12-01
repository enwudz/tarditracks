"""
gaitwave.py — leg-number-independent coordination coordinates from step timing.

Input: a step table with one row per step (like the `step_timing` tab):
    clip, legID (L1..R4), DownTime (stance onset), UpTime (swing onset),
    stance, swing, gait (cycle duration), duty,
    speed_during_step (px/s), average_tardigrade_length (px)

Core idea
---------
1. Continuous phase per leg: each leg's phase rises linearly from 0 to 1 between
   consecutive swing onsets (UpTime).
2. Sample the whole-body phase pattern once per reference-leg swing onset
   (default: L2 and R2), giving one relative-phase vector per half-stride.
3. Fit a traveling-wave model to the lateral legs (segments 1-3):

       theta(leg) = phi0 + a * s + c * side      (mod 1)

   s    = 0 for leg 3, 1 for leg 2, 2 for leg 1   (posterior -> anterior)
   side = 0 for left, 1 for right
   a    = ipsilateral lag: how much later (fraction of cycle) an anterior leg
          starts swing after its posterior neighbour   ("metachronal lag / cycle")
   c    = contralateral offset: right relative to left
   R    = fit quality (mean resultant length of the residuals, 1 = perfect wave)

   Canonical landmarks on the (a, c) torus:
       tripod             (1/2, 1/2)
       tetrapod           (1/3, 1/3) and (1/3, 2/3)   (mirror forms)
       "gallop" tetrapod  (1/3, 0)                    (same-segment pairs)
       wave / pentapod    (1/6, 1/2)                  (one leg at a time)

   For a quadruped the same model holds with one segment step (s = 0, 1),
   which is what makes these coordinates comparable across leg numbers.

Leg 4 is excluded from the wave fit and reported as its own offset relative to leg 3.
"""
import numpy as np
import pandas as pd

LATERAL = ["L1", "L2", "L3", "R1", "R2", "R3"]
SEG = {"L1": 2, "L2": 1, "L3": 0, "R1": 2, "R2": 1, "R3": 0}   # posterior=0
SIDE = {"L1": 0, "L2": 0, "L3": 0, "R1": 1, "R2": 1, "R3": 1}

LANDMARKS = {
    "tripod": (0.5, 0.5),
    "tetrapod A": (1 / 3, 1 / 3),
    "tetrapod B": (1 / 3, 2 / 3),
    "gallop": (1 / 3, 0.0),
    "wave": (1 / 6, 0.5),
}


def leg_phase_at(swing_onsets, t, max_gap):
    """Phase (0-1) of a leg at time t, from its sorted swing-onset times.
    NaN if t is not bracketed by two onsets less than max_gap apart."""
    i = np.searchsorted(swing_onsets, t, side="right") - 1
    if i < 0 or i + 1 >= len(swing_onsets):
        return np.nan
    t0, t1 = swing_onsets[i], swing_onsets[i + 1]
    if t1 - t0 > max_gap:
        return np.nan
    return (t - t0) / (t1 - t0)


def sample_phases(steps, ref_legs=("L2", "R2"), max_gap_factor=2.0):
    """One row per reference-leg swing onset with relative swing-onset phases
    of every leg (theta_leg, in cycles, relative to the reference) plus
    speed / duty / stride descriptors."""
    rows = []
    for clip, d in steps.groupby("clip", sort=False):
        onsets = {leg: np.sort(g["UpTime"].values) for leg, g in d.groupby("legID")}
        med_cycle = d["gait"].median()
        max_gap = max_gap_factor * med_cycle
        for ref in ref_legs:
            if ref not in onsets:
                continue
            refrows = d[d.legID == ref].sort_values("UpTime")
            for _, r in refrows.iterrows():
                t = r["UpTime"]
                rec = {"clip": clip, "ref": ref, "t": t,
                       "uniq_id": r["uniq_id"], "treatment": r["treatment"],
                       "cycle": r["gait"],
                       "speed_bl_s": r["speed_during_step"] / r["average_tardigrade_length"],
                       "cruising": r["cruising_during_step"]}
                for leg, on in onsets.items():
                    p = leg_phase_at(on, t, max_gap)
                    # swing onset of `leg` happened p cycles ago -> offset = -p
                    rec["theta_" + leg] = (-p) % 1.0 if np.isfinite(p) else np.nan
                # duty factor of lateral / rear steps in progress at t
                live = d[(d.DownTime <= t) & (d.DownTime + d["gait"] > t)]
                lat = live[live.legID.isin(LATERAL)]
                rear = live[live.legID.isin(["L4", "R4"])]
                rec["duty_lateral"] = lat["duty"].mean() if len(lat) else np.nan
                rec["duty_rear"] = rear["duty"].mean() if len(rear) else np.nan
                rows.append(rec)
    out = pd.DataFrame(rows)
    out["stride_freq"] = 1.0 / out["cycle"]
    out["rel_stride_len"] = out["speed_bl_s"] * out["cycle"]   # body lengths per cycle
    return out


def fit_wave(theta, legs=LATERAL, grid=0.01):
    """Fit theta = phi0 + a*s + c*side (mod 1) for each row of theta (N x len(legs)).
    Returns a, c, phi0, R arrays. Rows with any NaN return NaN."""
    theta = np.asarray(theta, float)
    s = np.array([SEG[l] for l in legs], float)
    side = np.array([SIDE[l] for l in legs], float)
    g = np.arange(0, 1, grid)
    A, C = np.meshgrid(g, g, indexing="ij")
    A, C = A.ravel(), C.ravel()
    pred = A[:, None] * s[None, :] + C[:, None] * side[None, :]          # G x L
    pred_e = np.exp(-2j * np.pi * pred)
    N = len(theta)
    a = np.full(N, np.nan); c = np.full(N, np.nan)
    phi0 = np.full(N, np.nan); R = np.full(N, np.nan)
    ok = np.all(np.isfinite(theta), axis=1)
    th_e = np.exp(2j * np.pi * np.where(ok[:, None], theta, 0))
    idx = np.where(ok)[0]
    for k in range(0, len(idx), 500):
        ii = idx[k:k + 500]
        z = th_e[ii] @ pred_e.T / len(legs)        # n x G : mean exp(i(theta-pred))
        best = np.abs(z).argmax(1)
        a[ii] = A[best]; c[ii] = C[best]
        zb = z[np.arange(len(ii)), best]
        R[ii] = np.abs(zb)
        phi0[ii] = (np.angle(zb) / (2 * np.pi)) % 1
    # local refinement
    from scipy.optimize import minimize
    for i in idx:
        def f(p):
            return -np.abs(np.mean(th_e[i] * np.exp(-2j * np.pi * (p[0] * s + p[1] * side))))
        res = minimize(f, [a[i], c[i]], method="Nelder-Mead",
                       options={"xatol": 1e-4, "fatol": 1e-6})
        a[i], c[i] = res.x % 1
        z = np.mean(th_e[i] * np.exp(-2j * np.pi * (a[i] * s + c[i] * side)))
        R[i] = np.abs(z); phi0[i] = (np.angle(z) / (2 * np.pi)) % 1
    return a, c, phi0, R


def add_wave_coordinates(samples):
    th = samples[["theta_" + l for l in LATERAL]].values
    a, c, phi0, R = fit_wave(th)
    out = samples.copy()
    out["ipsi_lag"] = a
    out["contra_offset"] = c
    out["wave_R"] = R
    # leg 4 relative to leg 3 on the same side (positive = leg 4 swings later)
    for side in "LR":
        out[f"{side}4_vs_{side}3"] = (out[f"theta_{side}4"] - out[f"theta_{side}3"]) % 1
    return out


def circ_features(samples, pairs=None):
    """cos/sin of relative phase differences between neighbouring legs —
    reference-free features for PCA / embeddings."""
    if pairs is None:
        pairs = [("L1", "L2"), ("L2", "L3"), ("R1", "R2"), ("R2", "R3"),
                 ("L1", "R1"), ("L2", "R2"), ("L3", "R3")]
    cols = {}
    for p, q in pairs:
        d = 2 * np.pi * (samples["theta_" + p] - samples["theta_" + q])
        cols[f"cos_{p}{q}"] = np.cos(d)
        cols[f"sin_{p}{q}"] = np.sin(d)
    return pd.DataFrame(cols, index=samples.index)


def landmark_thetas(a, c, legs=LATERAL):
    return {l: (a * SEG[l] + c * SIDE[l]) % 1 for l in legs}


# ---------------------------------------------------------------- disruption measures
# Signatures of disrupted coordination that the wave fit can miss, because the fit only
# sees strides in which all six lateral legs stepped cleanly. One row per animal.
#   analysable_frac   share of L2/R2 swing onsets at which all six lateral legs have a
#                     bracketing pair of swings (i.e. strides that reach the wave fit)
#   step_cv_lateral   mean over lateral legs of the step-period coefficient of variation
#   step_cv_rear      the same for legs 4
#   pause_frac        share of lateral steps whose stance lasts > 2x the animal's median
#   swing_outlier_frac share of lateral steps whose swing lasts > 2x the animal's median
#   lock_fail_ipsi    share of posterior-leg cycles (L2,L3,R2,R3) in which the anterior
#                     neighbour does not swing exactly once (extra or missed steps)
#   lock_fail_contra  the same for the right leg within each left leg's cycle
#   lock_fail_rear    the same for leg 3 within each leg 4 cycle
#   drift_ipsi / drift_contra   mean absolute cycle-to-cycle change in phi_I / phi_C
#                     (circular, in cycles); 0 = perfectly locked, ~0.25 = no locking
NEIGHBOURS_IPSI = [("L2", "L1"), ("L3", "L2"), ("R2", "R1"), ("R3", "R2")]
NEIGHBOURS_CONTRA = [("L1", "R1"), ("L2", "R2"), ("L3", "R3")]
NEIGHBOURS_REAR = [("L4", "L3"), ("R4", "R3")]


def _lock_fail(on_ref, on_other, max_gap):
    """For each reference cycle (consecutive onsets < max_gap apart), count swing onsets of
    the other leg inside it; return (n cycles, n cycles with a count other than 1)."""
    n = bad = 0
    for t0, t1 in zip(on_ref[:-1], on_ref[1:]):
        if t1 - t0 > max_gap:
            continue
        k = np.sum((on_other >= t0) & (on_other < t1))
        n += 1
        bad += (k != 1)
    return n, bad


def _drift(on_ref, on_other, max_gap):
    """Phase of the other leg's swing within each reference cycle, then the mean absolute
    circular change between consecutive cycles (cycles that pass the 1:1 test only)."""
    ph, idx = [], []
    for i, (t0, t1) in enumerate(zip(on_ref[:-1], on_ref[1:])):
        if t1 - t0 > max_gap:
            continue
        inside = on_other[(on_other >= t0) & (on_other < t1)]
        if len(inside) == 1:
            ph.append((inside[0] - t0) / (t1 - t0)); idx.append(i)
    ph, idx = np.array(ph), np.array(idx)
    if len(ph) < 2:
        return []
    keep = np.diff(idx) == 1                      # consecutive cycles only
    d = np.abs(((np.diff(ph) + 0.5) % 1) - 0.5)
    return list(d[keep])


def disruption_metrics(steps, samples=None, max_gap_factor=2.0):
    """Per-animal disruption measures (see block comment above)."""
    if samples is None:
        samples = sample_phases(steps)
    full = samples[[f"theta_{l}" for l in LATERAL]].notna().all(axis=1)
    analysable = full.groupby(samples["uniq_id"]).mean()
    rows = []
    for uid, s in steps.groupby("uniq_id"):
        acc = {k: [0, 0] for k in ("ipsi", "contra", "rear")}
        drift = {"ipsi": [], "contra": []}
        cv_lat, cv_rear = [], []
        lat = s[s.legID.isin(LATERAL)]
        med_st, med_sw = lat.stance.median(), lat.swing.median()
        for clip, c in s.groupby("clip"):
            on = {leg: np.sort(g.UpTime.values) for leg, g in c.groupby("legID")}
            gap = max_gap_factor * c["gait"].median()
            for leg, g in c.groupby("legID"):
                if len(g) >= 3:
                    cv = g["gait"].std() / g["gait"].mean()
                    (cv_lat if leg in LATERAL else cv_rear).append(cv)
            for kind, pairs in (("ipsi", NEIGHBOURS_IPSI), ("contra", NEIGHBOURS_CONTRA), ("rear", NEIGHBOURS_REAR)):
                for ref, other in pairs:
                    if ref in on and other in on:
                        n, b = _lock_fail(on[ref], on[other], gap)
                        acc[kind][0] += n; acc[kind][1] += b
                        if kind in drift:
                            drift[kind] += _drift(on[ref], on[other], gap)
        rows.append({
            "uniq_id": uid,
            "n_steps": len(s),
            "speed_bl_s": (s["speed_during_step"] / s["average_tardigrade_length"]).median(),
            "analysable_frac": analysable.get(uid, np.nan),
            "step_cv_lateral": np.mean(cv_lat) if cv_lat else np.nan,
            "step_cv_rear": np.mean(cv_rear) if cv_rear else np.nan,
            "pause_frac": (lat.stance > 2 * med_st).mean(),
            "swing_outlier_frac": (lat.swing > 2 * med_sw).mean(),
            "lock_fail_ipsi": acc["ipsi"][1] / acc["ipsi"][0] if acc["ipsi"][0] else np.nan,
            "lock_fail_contra": acc["contra"][1] / acc["contra"][0] if acc["contra"][0] else np.nan,
            "lock_fail_rear": acc["rear"][1] / acc["rear"][0] if acc["rear"][0] else np.nan,
            "drift_ipsi": np.mean(drift["ipsi"]) if drift["ipsi"] else np.nan,
            "drift_contra": np.mean(drift["contra"]) if drift["contra"] else np.nan,
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- pairwise view
# Offsets defined as in Anderson et al. 2024: phi_I = swing onset of the anterior
# neighbour relative to the posterior leg; phi_C = swing onset of the right leg relative
# to the left leg in the same segment; both as fractions of the step cycle.
# Unlike the wave fit, each segment pair keeps its own value, so mixed patterns
# (e.g. one pair near 1/3 and the other near 2/3) stay visible.
PAIR_ROWS = [  # (side, posterior leg, anterior neighbour, segment for phi_C)
    ("L", "L2", "L1", "2"), ("L", "L3", "L2", "3"),
    ("R", "R2", "R1", "2"), ("R", "R3", "R2", "3"),
]


def pairwise_offsets(steps, max_cycles=1.0):
    """Direct pairwise offsets from the step table, measured as in Anderson et al. 2024.

    One row per step of a posterior leg (L2, L3, R2, R3):
        phi_I = (next swing onset of the anterior neighbour - this leg's swing onset)
                / this leg's step period ('gait')
        phi_C = (next swing onset of the right leg in the same segment - left leg's swing
                onset) / left leg's step period, taken from the left leg's step in the
                same cycle (so both rows of a segment share one phi_C)
    Offsets above max_cycles (a missed or paused step) are dropped.
    Unlike interpolated phases, these use only measured swing onsets, so they match the
    published 'anterior_offsets' / 'contralateral_offsets' columns divided by 'gait'."""
    onsets = {(c, l): np.sort(g["UpTime"].values) for (c, l), g in steps.groupby(["clip", "legID"])}

    def next_after(clip, leg, t):
        o = onsets.get((clip, leg))
        if o is None:
            return np.nan
        k = np.searchsorted(o, t, side="left")
        return o[k] if k < len(o) else np.nan

    rows = []
    for _, r in steps[steps.legID.isin(["L2", "L3", "R2", "R3"])].iterrows():
        side, seg = r.legID[0], r.legID[1]
        ant = side + str(int(seg) - 1)
        phi_I = (next_after(r["clip"], ant, r.UpTime) - r.UpTime) / r["gait"]
        # contralateral offset of this segment, measured from the left leg's swing
        if side == "L":
            left_t, left_gait = r.UpTime, r["gait"]
        else:
            lo = onsets.get((r["clip"], "L" + seg))
            if lo is None:
                continue
            k = np.searchsorted(lo, r.UpTime, side="right") - 1      # left swing preceding this right swing
            if k < 0:
                continue
            left_t = lo[k]
            lrow = steps[(steps["clip"] == r["clip"]) & (steps.legID == "L" + seg) & (steps.UpTime == left_t)]
            left_gait = lrow["gait"].iloc[0] if len(lrow) else np.nan
        phi_C = (next_after(r["clip"], "R" + seg, left_t) - left_t) / left_gait
        rows.append({"clip": r["clip"], "uniq_id": r["uniq_id"], "leg": r.legID, "t": r.UpTime,
                     "speed_bl_s": r["speed_during_step"] / r["average_tardigrade_length"],
                     "phi_I": phi_I, "phi_C": phi_C})
    d = pd.DataFrame(rows)
    keep = d.phi_I.between(0, max_cycles) & d.phi_C.between(0, max_cycles)
    return d[keep].reset_index(drop=True)


def plot_pairwise_density(pairs, path, edges=(0.23, 0.35), bins=24, title=None):
    """phi_C against phi_I in speed partitions (default thresholds from Anderson et al.
    2024: <0.23, 0.23-0.35, >0.35 body lengths/s), with canonical patterns marked."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cuts = [-np.inf, *edges, np.inf]
    names = [f"< {edges[0]}"] + [f"{a}–{b}" for a, b in zip(edges[:-1], edges[1:])] + [f"> {edges[-1]}"]
    part = pd.cut(pairs["speed_bl_s"], cuts, labels=names)
    fig, axes = plt.subplots(1, len(names), figsize=(4.8 * len(names), 4.6), sharey=True)
    for ax, name in zip(np.atleast_1d(axes), names):
        g = pairs[part == name]
        H, _, _ = np.histogram2d(g.phi_I, g.phi_C, bins=bins, range=[[0, 1], [0, 1]])
        H = H / max(len(g), 1)
        ax.imshow(H.T, origin="lower", extent=[0, 1, 0, 1], cmap="magma", aspect="auto")
        for lab, (a, c) in LANDMARKS.items():
            ax.scatter(a, c, marker="x", c="cyan", s=34)
            ax.text(a + .015, c + .015, lab, color="cyan", fontsize=8)
        for v in (1 / 3, 2 / 3):
            ax.axvline(v, color="white", lw=0.5, ls=":")
            ax.axhline(v, color="white", lw=0.5, ls=":")
        ax.set_title(f"{name} BL/s (n = {len(g)} steps)", fontsize=10)
        ax.set_xlabel("ϕI: anterior neighbour after this leg (step periods)")
    np.atleast_1d(axes)[0].set_ylabel("ϕC: right after left, same segment (step periods)")
    if title:
        fig.suptitle(title)
    plt.tight_layout()
    plt.savefig(path, dpi=130)
    plt.close(fig)

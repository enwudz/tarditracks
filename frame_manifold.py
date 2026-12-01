"""
frame_manifold.py — DeAngelis-style manifold from step timing (one point per video frame).

Usage:
    python frame_manifold.py STEPS.xlsx [outdir] [--species NAME] [--max-frames 40000]
                             [--pca]            force PCA even if umap-learn is installed
                             [--include-rear]   add legs 4 to the embedding

Claw positions aren't in the step table, so each leg's fore-aft position is reconstructed
from its own steps: during stance the foot moves backward at constant speed from +A/2 to
-A/2, during swing it returns forward, where A is that step's length in body lengths and
stance/swing durations are the measured ones. This keeps what DeAngelis et al. (2019)
embed — phase, duty factor (how many feet are down) and step amplitude — but only along
the body axis.

Writes:
    frame_positions.csv   per-frame reconstructed positions + speed, step frequency, feet down
    frame_manifold.csv    the 3-D embedding with the same per-frame annotations
    frame_manifold.png    panels like DeAngelis Fig. 2: frequency, L2 and R2 position,
                          number of lateral feet in stance
"""
import argparse, os, warnings
import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("xlsx")
ap.add_argument("outdir", nargs="?", default="frame_manifold_out")
ap.add_argument("--species", default=None)
ap.add_argument("--max-frames", type=int, default=40000)
ap.add_argument("--pca", action="store_true")
ap.add_argument("--include-rear", action="store_true")
args = ap.parse_args()
os.makedirs(args.outdir, exist_ok=True)

LAT = ["L1", "L2", "L3", "R1", "R2", "R3"]
LEGS = LAT + (["L4", "R4"] if args.include_rear else [])

steps = pd.read_excel(args.xlsx, "step_timing")
frames = pd.read_excel(args.xlsx, "gait_speeds")[["clip", "frametimes", "speed (bodylength/s)"]]
species = args.species or "species"

# ---- 1. reconstruct fore-aft position of each foot at every video frame
out = []
for clip, fr in frames.groupby("clip"):
    s = steps[steps["clip"] == clip]
    if s.empty:
        continue
    t = np.sort(fr.frametimes.values)
    d = pd.DataFrame({"clip": clip, "t": t,
                      "speed": fr.sort_values("frametimes")["speed (bodylength/s)"].values,
                      "uniq_id": s["uniq_id"].iloc[0]})
    freqs, down = [], []
    for leg in LEGS:
        g = s[s.legID == leg].sort_values("DownTime")
        pos = np.full(len(t), np.nan); fq = np.full(len(t), np.nan); st = np.full(len(t), np.nan)
        for _, r in g.iterrows():
            A = r["distance_during_step"] / r["average_tardigrade_length"]   # step length, body lengths
            t0, tu, t1 = r.DownTime, r.UpTime, r.DownTime + r["gait"]
            m1 = (t >= t0) & (t < tu)            # stance: +A/2 -> -A/2
            m2 = (t >= tu) & (t < t1)            # swing:  -A/2 -> +A/2
            pos[m1] = A * (0.5 - (t[m1] - t0) / max(tu - t0, 1e-9))
            pos[m2] = A * (-0.5 + (t[m2] - tu) / max(t1 - tu, 1e-9))
            fq[m1 | m2] = 1.0 / r["gait"]
            st[m1] = 1; st[m2] = 0
        d["pos_" + leg] = pos
        if leg in LAT:
            freqs.append(fq); down.append(st)
    with warnings.catch_warnings():   # frames with no lateral leg mid-step give NaN; they're dropped below
        warnings.simplefilter("ignore", RuntimeWarning)
        d["step_freq"] = np.nanmean(np.vstack(freqs), axis=0)
    d["feet_down"] = np.sum(np.vstack(down), axis=0)   # lateral feet in stance
    d.loc[np.isnan(np.vstack(down)).any(axis=0), "feet_down"] = np.nan
    out.append(d)
F = pd.concat(out, ignore_index=True).dropna(subset=["pos_" + l for l in LEGS] + ["feet_down"])
F["species"] = species
F.to_csv(os.path.join(args.outdir, "frame_positions.csv"), index=False)
print(len(F), "frames with all legs reconstructed, from", F["clip"].nunique(), "clips")

# ---- 2. embed (UMAP if available, else PCA)
X = F[["pos_" + l for l in LEGS]].values
rng = np.random.default_rng(0)
idx = rng.choice(len(F), min(args.max_frames, len(F)), replace=False)
E = F.iloc[idx].reset_index(drop=True)
method = "PCA"
if not args.pca:
    try:
        import umap
        model = umap.UMAP(n_components=3, n_neighbors=50, min_dist=0.1, random_state=0)
        Z = model.fit_transform(X[idx]); method = "UMAP"
    except ImportError:
        print("umap-learn not installed: using PCA")
if method == "PCA":
    from sklearn.decomposition import PCA
    p = PCA(3).fit(X[idx]); Z = p.transform(X[idx])
    print("PCA variance explained:", np.round(p.explained_variance_ratio_, 3))
E[["e1", "e2", "e3"]] = Z
E.to_csv(os.path.join(args.outdir, "frame_manifold.csv"), index=False)

# ---- 3. figure, panels as in DeAngelis et al. 2019 Fig. 2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
fig = plt.figure(figsize=(16, 4.6))
panels = [("step_freq", "step frequency (Hz)", "Reds", None),
          ("pos_L2", "L2 fore-aft position (BL)", "RdBu_r", "sym"),
          ("pos_R2", "R2 fore-aft position (BL)", "RdBu_r", "sym"),
          ("feet_down", "lateral feet in stance", "turbo", None)]
for i, (col, lab, cmap, sym) in enumerate(panels):
    ax = fig.add_subplot(1, 4, i + 1, projection="3d")
    v = E[col].values
    kw = {}
    if sym:
        lim = np.nanpercentile(np.abs(v), 98); kw = dict(vmin=-lim, vmax=lim)
    sc = ax.scatter(E.e1, E.e2, E.e3, c=v, cmap=cmap, s=0.6, **kw)
    ax.set_title(lab, fontsize=10); ax.set_xticks([]); ax.set_yticks([]); ax.set_zticks([])
    plt.colorbar(sc, ax=ax, shrink=0.6)
fig.suptitle(f"{species}: {method} of reconstructed foot positions, {len(E)} frames")
plt.tight_layout()
plt.savefig(os.path.join(args.outdir, "frame_manifold.png"), dpi=130)
print("Wrote", os.path.join(args.outdir, "frame_manifold.png"), "using", method)

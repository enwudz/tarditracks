"""
compare_species.py — put several species on one map and test whether they differ.

Usage:
    python compare_species.py OUTDIR strides_A.csv strides_B.csv [...]
                              [--umap-model MODEL.pkl] [--reference SPECIES]

Each strides CSV comes from run_analysis.py (run once per species, with --species).
Writes to OUTDIR:
    speed_paths.png               per-species medians across speed bins
    torus_by_species.png          (ipsilateral lag, contralateral offset) density per species
    umap_species.png              all species on one UMAP map (with --umap-model)
    species_models.txt / .csv     mixed models with species x speed terms (needs statsmodels)

Recommended workflow:
    python run_analysis.py exemplaris.xlsx out_ex --species exemplaris --umap-fit ref_umap.pkl
    python run_analysis.py other.xlsx      out_ot --species other      --umap-model ref_umap.pkl
    python compare_species.py comparison out_ex/strides.csv out_ot/strides.csv --umap-model ref_umap.pkl
"""
import argparse, os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import manifold_stats as ms

ap = argparse.ArgumentParser()
ap.add_argument("outdir")
ap.add_argument("csvs", nargs="+")
ap.add_argument("--umap-model")
ap.add_argument("--reference", help="species used as the baseline in the models")
args = ap.parse_args()
os.makedirs(args.outdir, exist_ok=True)

d = pd.concat([pd.read_csv(p) for p in args.csvs], ignore_index=True)
if "species" not in d or d["species"].nunique() < 2:
    raise SystemExit("Need strides from at least two species (run run_analysis.py with --species).")
# animal ids could repeat across datasets; make them unique per species
d["uniq_id"] = d["species"].astype(str) + ":" + d["uniq_id"].astype(str)
species = sorted(d["species"].unique())
print({s: int((d.species == s).sum()) for s in species}, "strides")

# 1. speed paths: medians in speed bins shared by all species (equal-count over the pooled data)
edges = np.unique(np.quantile(d.speed_bl_s, np.linspace(0, 1, 9)))
d["sbin"] = pd.cut(d.speed_bl_s, edges, include_lowest=True)
fig, axes = plt.subplots(1, 4, figsize=(16, 3.8))
for sp, g in d.groupby("species"):
    m = g.groupby("sbin", observed=True).agg(speed=("speed_bl_s", "median"), n=("speed_bl_s", "size"),
                                             a=("ipsi_lag", "median"), c=("contra_fold", "median"),
                                             duty=("duty_lateral", "median"), R=("wave_R", "median"))
    m = m[m.n >= 20]                                  # skip sparsely sampled bins
    for ax, col in zip(axes, ["a", "c", "duty", "R"]):
        ax.plot(m.speed, m[col], "o-", label=sp)
for ax, t in zip(axes, ["ipsilateral lag", "contralateral offset (folded)", "duty factor", "wave-fit R"]):
    ax.set_title(t); ax.set_xlabel("speed (BL/s)")
axes[0].legend()
plt.tight_layout(); plt.savefig(os.path.join(args.outdir, "speed_paths.png"), dpi=130); plt.close(fig)

# 2. torus density per species
fig, axes = plt.subplots(1, len(species), figsize=(4.6 * len(species), 4.2), squeeze=False)
for ax, sp in zip(axes[0], species):
    g = d[d.species == sp]
    H, _, _ = np.histogram2d(g.ipsi_lag, g.contra_offset, bins=25, range=[[0, 1], [0, 1]])
    ax.imshow(H.T, origin="lower", extent=[0, 1, 0, 1], cmap="magma", aspect="auto")
    for name, (a, c) in {"tripod": (.5, .5), "tetrapod": (1/3, 1/3), "tetrapod'": (1/3, 2/3),
                         "gallop": (1/3, 0), "wave": (1/6, .5)}.items():
        ax.scatter(a, c, marker="x", c="cyan", s=30); ax.text(a + .01, c + .01, name, color="cyan", fontsize=7)
    ax.set_title(f"{sp} (n = {len(g)})"); ax.set_xlabel("ipsilateral lag")
axes[0][0].set_ylabel("contralateral offset")
plt.tight_layout(); plt.savefig(os.path.join(args.outdir, "torus_by_species.png"), dpi=130); plt.close(fig)

# 3. one UMAP map for all species
if args.umap_model:
    if not ms.HAVE_UMAP:
        print("UMAP skipped: umap-learn is not installed")
    else:
        model = ms.load_umap(args.umap_model)
        emb = ms.project_umap(model, d)
        ms.plot_umap(d, emb, os.path.join(args.outdir, "umap_species.png"), color="species",
                     title="All species projected onto the reference UMAP map")

# 4. mixed models with species x speed terms
if not ms.HAVE_SM:
    print("Mixed models skipped: statsmodels is not installed")
else:
    tbl = ms.species_comparison_report(d, reference=args.reference)
    ms.write_report(tbl, os.path.join(args.outdir, "species_models.txt"),
                    "Species comparison: coordination ~ speed x species (mixed models)")
    print("Species models written to", os.path.join(args.outdir, "species_models.txt"))

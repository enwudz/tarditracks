"""
run_analysis.py — coordination coordinates, embeddings and statistics for one species.

Usage:
    python run_analysis.py STEPS.xlsx [outdir] [--species NAME]
                           [--umap-fit MODEL.pkl | --umap-model MODEL.pkl] [--no-stats]

    --species NAME      label written into every row (default: taken from the
                        'treatment' column when it has one value, else 'species1')
    --umap-fit PATH     fit UMAP on this dataset and save the model to PATH
    --umap-model PATH   project this dataset onto a UMAP model saved earlier
                        (fit on a reference species), so species share one map
    --no-stats          skip the mixed-model report

Reads the step_timing, gait_speeds, path_summaries and step_summaries tabs, then writes
    strides.csv / strides.json      one row per half-stride (L2 or R2 swing onset)
    individuals.csv / .json         per-animal medians + the paper's metachronal lag
    pairwise.csv, pairwise_by_speed.png   per-segment-pair offsets (phi_I, phi_C) by speed
    disruption.csv                  per-animal disruption measures (gaitwave.disruption_metrics)
    umap.png                        when UMAP runs
    mixed_models.txt / .csv         when statsmodels is installed
Requires numpy, pandas, scipy, scikit-learn; optional umap-learn, statsmodels, matplotlib.
gaitwave.py and manifold_stats.py must sit in the same folder.
"""
import argparse, os, json
import numpy as np
import pandas as pd
from sklearn.manifold import TSNE
from gaitwave import sample_phases, add_wave_coordinates, circ_features, pairwise_offsets, plot_pairwise_density, disruption_metrics
import manifold_stats as ms

ap = argparse.ArgumentParser()
ap.add_argument("xlsx")
ap.add_argument("outdir", nargs="?", default=".")
ap.add_argument("--species")
g = ap.add_mutually_exclusive_group()
g.add_argument("--umap-fit")
g.add_argument("--umap-model")
ap.add_argument("--no-stats", action="store_true")
args = ap.parse_args()
out = args.outdir
os.makedirs(out, exist_ok=True)

steps = pd.read_excel(args.xlsx, "step_timing")
gaits = pd.read_excel(args.xlsx, "gait_speeds")
paths = pd.read_excel(args.xlsx, "path_summaries")
summ = pd.read_excel(args.xlsx, "step_summaries")

species = args.species
if species is None:
    t = steps["treatment"].dropna().unique() if "treatment" in steps else []
    species = str(t[0]) if len(t) == 1 else "species1"

# 1. relative phases at each L2 / R2 swing onset, 2. traveling-wave fit
samples_all = sample_phases(steps)
s = add_wave_coordinates(samples_all)
f = s.dropna(subset=["ipsi_lag"]).copy()           # strides with all six lateral legs
f["contra_fold"] = np.minimum(f.contra_offset, 1 - f.contra_offset)
f["species"] = species

# 3. frame-based gait label (from the published pipeline) at the sample time
labels = []
by_clip = {k: v.sort_values("frametimes") for k, v in gaits.groupby("clip")}
for clip, t in zip(f["clip"], f["t"]):
    gg = by_clip.get(clip)
    if gg is None:
        labels.append(None); continue
    i = min(np.searchsorted(gg.frametimes.values, t), len(gg) - 1)
    labels.append(gg.gaits_lateral.values[i])
f["gait_label"] = labels
f = f.reset_index(drop=True)

# 4a. t-SNE (always available; its map can't take new species)
X = circ_features(f).values
f[["tsne1", "tsne2"]] = TSNE(2, perplexity=40, random_state=0, init="pca").fit_transform(X)

# 4b. UMAP (optional): fit and save a reusable map, or project onto an existing one
f["umap1"] = np.nan; f["umap2"] = np.nan
if args.umap_fit or args.umap_model:
    if not ms.HAVE_UMAP:
        print("UMAP skipped: umap-learn is not installed (pip install umap-learn)")
    else:
        if args.umap_fit:
            model, emb = ms.fit_umap(f)
            ms.save_umap(model, args.umap_fit)
            print("UMAP fitted on", species, "and saved to", args.umap_fit)
        else:
            model = ms.load_umap(args.umap_model)
            emb = ms.project_umap(model, f)
            print(species, "projected onto UMAP model", args.umap_model)
        f[["umap1", "umap2"]] = emb
        try:
            ms.plot_umap(f, emb, os.path.join(out, "umap.png"),
                         title=f"{species}: UMAP coloured by speed (BL/s)")
        except ImportError:
            pass

cols = ["species", "uniq_id", "treatment", "clip", "t", "ref", "speed_bl_s", "stride_freq",
        "rel_stride_len", "duty_lateral", "duty_rear", "ipsi_lag", "contra_offset",
        "contra_fold", "wave_R", "L4_vs_L3", "R4_vs_R3", "gait_label", "tsne1", "tsne2",
        "umap1", "umap2"] + ms.THETA_COLS + ["theta_L4", "theta_R4"]
f[cols].to_csv(os.path.join(out, "strides.csv"), index=False)

# 4c. pairwise view: direct per-step offsets measured as in Anderson et al. 2024, kept alongside the wave fit
pairs = pairwise_offsets(steps).assign(species=species)
pairs.to_csv(os.path.join(out, "pairwise.csv"), index=False)
try:
    plot_pairwise_density(pairs, os.path.join(out, "pairwise_by_speed.png"),
                          title=f"{species}: pairwise phase offsets by speed")
except ImportError:
    print("pairwise figure skipped: matplotlib is not installed")

# 4d. disruption measures per animal (signatures the wave fit can miss)
disruption_metrics(steps, samples_all).assign(species=species).to_csv(os.path.join(out, "disruption.csv"), index=False)

# 5. per-animal medians + the paper's own metachronal lag for validation
ind = f.groupby("uniq_id").agg(strides=("t", "size"), speed_bl_s=("speed_bl_s", "median"),
                               ipsi_lag=("ipsi_lag", "median"), contra_fold=("contra_fold", "median"),
                               wave_R=("wave_R", "median"), duty_lateral=("duty_lateral", "median"))
ind = ind.join(paths.set_index("Identifier")[["Body Length (mm)"]].rename(columns={"Body Length (mm)": "body_length_mm"}))
if "Metachronal lag (normalized, lateral legs)" in summ:
    ind = ind.join((summ.set_index("Identifier")["Metachronal lag (normalized, lateral legs)"] / 2).rename("paper_mcl_per_segment"))
ind.insert(0, "species", species)
ind.reset_index().to_csv(os.path.join(out, "individuals.csv"), index=False)

# 6. mixed models (optional)
if not args.no_stats:
    if not ms.HAVE_SM:
        print("Mixed models skipped: statsmodels is not installed (pip install statsmodels)")
    else:
        tbl = ms.mixed_model_report(f)
        ms.write_report(tbl, os.path.join(out, "mixed_models.txt"),
                        f"{species}: speed effects on coordination (mixed models)")
        print("Mixed-model report written to", os.path.join(out, "mixed_models.txt"))

# 7. JSON copies that carry the code that made them (for the results page)
here = os.path.dirname(os.path.abspath(__file__))
code = [{"label": n, "value": open(os.path.join(here, n)).read(), "type": "code", "lang": "python"}
        for n in ("gaitwave.py", "manifold_stats.py", "run_analysis.py")]
src = {"label": "Input", "value": os.path.basename(args.xlsx) + " (step_timing, gait_speeds, path_summaries, step_summaries)"}


def dump(df, name):
    rows = json.loads(df.to_json(orient="records", double_precision=4))
    json.dump({"rows": rows, "meta": code + [src]}, open(os.path.join(out, name), "w"))


fr = f[[c for c in cols if c not in ("clip", "t", "ref", "treatment") and not c.startswith("theta")]].copy()
fr["uniq_id"] = fr["uniq_id"].str.replace("_exemplaris", "").str.replace("_unknown", "")
dump(fr, "strides.json")
ind2 = ind.reset_index(); ind2["uniq_id"] = ind2["uniq_id"].str.replace("_exemplaris", "").str.replace("_unknown", "")
dump(ind2, "individuals.json")
print(len(f), "strides from", f.uniq_id.nunique(), "animals")

"""
manifold_stats.py — optional UMAP embedding and mixed-model statistics for gaitwave output.

Both parts are optional: they run only when their package is installed.
    UMAP          pip install umap-learn
    mixed models  pip install statsmodels

UMAP
----
fit_umap(strides)               fit on one dataset, return (model, embedding)
save_umap(model, path)          pickle the fitted model
load_umap(path)                 load it again
project_umap(model, strides)    place NEW strides (e.g. another species) on an existing map

Fit once on a reference species, save the model, then project every other species onto
that same map. UMAP is for looking at where strides sit; quantitative comparisons should
use the explicit coordinates (ipsi_lag, contra_offset, duty_lateral, wave_R).

Mixed models
------------
mixed_model_report(strides)         speed effects within one species
species_comparison_report(strides)  needs a 'species' column; tests species x speed

Each model has a random intercept per animal (uniq_id). Speed is split into an
animal's mean speed (between-animal) and each stride's deviation from that mean
(within-animal), so the two kinds of speed effect aren't mixed together.

Outcomes:
    wave_R, duty_lateral, ipsi_lag   modelled directly (ipsi_lag is tightly clustered,
                                     so its wrap-around at 0/1 doesn't matter in practice)
    contra_cos, contra_sin           cos and sin of 2*pi*contra_offset: the contralateral
                                     offset wraps and is broad at low speed, so it is
                                     modelled as a point on the circle
    contra_fold                      min(c, 1-c): distance from in-phase (0) toward
                                     antiphase (0.5), a simple linear summary
"""
import pickle
import warnings
import numpy as np
import pandas as pd

from gaitwave import circ_features

try:
    import umap  # umap-learn
    HAVE_UMAP = True
except ImportError:
    HAVE_UMAP = False

try:
    import statsmodels.formula.api as smf
    HAVE_SM = True
except ImportError:
    HAVE_SM = False

THETA_COLS = ["theta_L1", "theta_L2", "theta_L3", "theta_R1", "theta_R2", "theta_R3"]
OUTCOMES = ["wave_R", "duty_lateral", "ipsi_lag", "contra_fold", "contra_cos", "contra_sin"]


# ---------------------------------------------------------------- UMAP
def _features(strides):
    missing = [c for c in THETA_COLS if c not in strides]
    if missing:
        raise ValueError(f"strides table lacks phase columns {missing}; rerun run_analysis.py")
    ok = strides[THETA_COLS].notna().all(axis=1)
    return circ_features(strides[ok]).values, ok


def fit_umap(strides, n_neighbors=30, min_dist=0.1, random_state=0):
    if not HAVE_UMAP:
        raise ImportError("umap-learn is not installed (pip install umap-learn)")
    X, ok = _features(strides)
    model = umap.UMAP(n_neighbors=n_neighbors, min_dist=min_dist, metric="euclidean",
                      random_state=random_state)
    emb = np.full((len(strides), 2), np.nan)
    emb[ok.values] = model.fit_transform(X)
    return model, emb


def project_umap(model, strides):
    X, ok = _features(strides)
    emb = np.full((len(strides), 2), np.nan)
    emb[ok.values] = model.transform(X)
    return emb


def save_umap(model, path):
    with open(path, "wb") as fh:
        pickle.dump(model, fh)


def load_umap(path):
    if not HAVE_UMAP:
        raise ImportError("umap-learn is not installed (pip install umap-learn)")
    with open(path, "rb") as fh:
        return pickle.load(fh)


def plot_umap(strides, emb, path, color="speed_bl_s", title=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    if strides[color].dtype == object:
        for lab, idx in strides.groupby(color).groups.items():
            e = emb[strides.index.get_indexer(idx)]
            ax.scatter(e[:, 0], e[:, 1], s=4, label=str(lab))
        ax.legend(markerscale=3, fontsize=8)
    else:
        sc = ax.scatter(emb[:, 0], emb[:, 1], c=strides[color], s=4, cmap="viridis")
        plt.colorbar(sc, ax=ax, label=color)
    ax.set_xlabel("UMAP 1"); ax.set_ylabel("UMAP 2")
    ax.set_title(title or f"UMAP of neighbouring-leg phase differences, coloured by {color}")
    plt.tight_layout(); plt.savefig(path, dpi=130); plt.close(fig)


# ---------------------------------------------------------------- mixed models
def _prepare(strides):
    d = strides.dropna(subset=["ipsi_lag", "speed_bl_s"]).copy()
    d["contra_cos"] = np.cos(2 * np.pi * d["contra_offset"])
    d["contra_sin"] = np.sin(2 * np.pi * d["contra_offset"])
    if "contra_fold" not in d:
        d["contra_fold"] = np.minimum(d["contra_offset"], 1 - d["contra_offset"])
    animal_mean = d.groupby("uniq_id")["speed_bl_s"].transform("mean")
    d["speed_between"] = animal_mean - animal_mean.mean()     # animal's mean speed, centred
    d["speed_within"] = d["speed_bl_s"] - animal_mean         # stride's deviation from it
    return d


def _fit(formula, data, groups="uniq_id"):
    """Random intercept per animal; tries REML with lbfgs, then falls back.
    statsmodels' warnings are captured (not printed) and attached to the result as
    res.fit_warnings, so the report can show them next to the model they came from."""
    model = smf.mixedlm(formula, data, groups=data[groups])
    for method in ("lbfgs", "powell", "nm"):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            try:
                res = model.fit(reml=True, method=method)
            except Exception:
                continue
        if np.all(np.isfinite(res.params)):
            msgs = sorted({type(w.message).__name__ + ": " + str(w.message).split("\n")[0] for w in caught})
            res.fit_warnings = msgs
            res.fit_method = method
            return res
    return None


def _table(res, outcome):
    if res is None:
        return pd.DataFrame([{"outcome": outcome, "term": "(model did not converge)"}])
    ci = res.conf_int()
    rows = []
    for term in res.fe_params.index:
        rows.append({"outcome": outcome, "term": term, "estimate": res.fe_params[term],
                     "se": res.bse_fe[term], "ci_low": ci.loc[term, 0], "ci_high": ci.loc[term, 1],
                     "p": res.pvalues[term]})
    tbl = pd.DataFrame(rows)
    var_animal = float(res.cov_re.iloc[0, 0])
    tbl["animal_var_share"] = var_animal / (var_animal + res.scale)   # intraclass correlation
    tbl["n_strides"] = int(res.nobs)
    tbl["n_animals"] = len(res.random_effects)
    tbl["converged"] = bool(res.converged)
    tbl["fit_method"] = getattr(res, "fit_method", "")
    tbl["fit_warnings"] = "; ".join(getattr(res, "fit_warnings", []))
    # the warnings only matter if the final fit put (almost) no variance between animals
    tbl["animal_var_at_zero"] = var_animal / (var_animal + res.scale) < 0.01
    return tbl


def mixed_model_report(strides, outcomes=OUTCOMES):
    """outcome ~ speed_within + speed_between + (1 | animal), for each outcome."""
    if not HAVE_SM:
        raise ImportError("statsmodels is not installed (pip install statsmodels)")
    d = _prepare(strides)
    return pd.concat([_table(_fit(f"{y} ~ speed_within + speed_between", d), y) for y in outcomes],
                     ignore_index=True)


def species_comparison_report(strides, outcomes=OUTCOMES, reference=None):
    """outcome ~ (speed_within + speed_between) * species + (1 | animal).
    The speed:species terms test whether species follow different speed paths."""
    if not HAVE_SM:
        raise ImportError("statsmodels is not installed (pip install statsmodels)")
    if "species" not in strides or strides["species"].nunique() < 2:
        raise ValueError("needs a 'species' column with at least two species")
    d = _prepare(strides)
    ref = reference or sorted(d["species"].unique())[0]
    sp = f"C(species, Treatment(reference='{ref}'))"
    return pd.concat([_table(_fit(f"{y} ~ (speed_within + speed_between) * {sp}", d), y)
                      for y in outcomes], ignore_index=True)


def write_report(tbl, path, title):
    """Readable text report plus a CSV next to it."""
    tbl.to_csv(path.rsplit(".", 1)[0] + ".csv", index=False)
    with open(path, "w") as fh:
        fh.write(title + "\n" + "=" * len(title) + "\n")
        fh.write("Random intercept per animal. speed_within = stride speed minus the animal's mean "
                 "(BL/s); speed_between = the animal's mean speed, centred.\n"
                 "animal_var_share = share of residual variance that sits between animals.\n\n")
        for y, g in tbl.groupby("outcome", sort=False):
            fh.write(f"--- {y}")
            if "n_strides" in g and g["n_strides"].notna().any():
                fh.write(f"  (n = {int(g['n_strides'].iloc[0])} strides, "
                         f"{int(g['n_animals'].iloc[0])} animals, "
                         f"animal share {g['animal_var_share'].iloc[0]:.2f}"
                         f"{'' if g['converged'].iloc[0] else ', NOT CONVERGED'})")
            fh.write("\n")
            if "animal_var_at_zero" in g and bool(g["animal_var_at_zero"].iloc[0]):
                fh.write("  NOTE: between-animal variance estimated at ~0; the random intercept adds "
                         "nothing here, so treat p-values as if strides were independent.\n")
            if "fit_warnings" in g and isinstance(g["fit_warnings"].iloc[0], str) and g["fit_warnings"].iloc[0]:
                fh.write(f"  (fit warnings, {g['fit_method'].iloc[0]}: {g['fit_warnings'].iloc[0]})\n")
            for _, r in g.iterrows():
                if pd.isna(r.get("estimate")):
                    fh.write(f"  {r['term']}\n"); continue
                fh.write(f"  {r['term']:<60s} {r['estimate']:+.4f}  "
                         f"[{r['ci_low']:+.4f}, {r['ci_high']:+.4f}]  p = {r['p']:.3g}\n")
            fh.write("\n")

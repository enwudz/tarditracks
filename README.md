# Interleg coordination: manifold analysis

Code and data for quantifying interleg coordination in tardigrades in a way that does not
depend on leg number, so that species, life stages, treatments and other animals (insects,
spiders, quadrupeds, humans) can be placed on the same axes.

The working notes, figures and results are in the Google Doc *Quantifying interleg
coordination across tardigrade species*.

## Core idea

Each half-stride is described by a travelling wave fitted to the phases of the legs:

    theta(leg) = phi0 + a * segment + c * side      (mod 1)

- **a (ipsilateral lag):** how much later (in cycles) the next leg forward on the same side starts its swing.
- **c (contralateral offset):** how much later the right leg starts than the left leg of the same pair.
- **R (wave-fit R):** how well one wave describes all the legs (1 = perfect). Random phases give about 0.78.

These numbers mean the same thing for any number of legs. Duty factor, speed, stride
frequency and relative stride length are kept alongside them. Reference points: tripod or
trot (½, ½), tetrapod (⅓, ⅓) and (⅓, ⅔), wave (⅙, ½), pace (0, ½).

## Requirements

Python 3 with numpy, pandas, scipy, scikit-learn and matplotlib. Optional: `umap-learn`
for UMAP maps, `statsmodels` for the mixed models. Scripts must sit in the same folder as
the modules they import.

## Data

| File | Contents |
|---|---|
| `exemplaris.xlsx` | *Hypsibius exemplaris* adults, the Anderson et al. 2024 data (103 animals). The `step_timing` tab has one row per step: clip, legID, DownTime, UpTime, stance, swing, gait, duty, speed. |
| `juveniles.xlsx` | *H. exemplaris* juveniles |
| `ramazzottius.xlsx` | *Ramazzottius* sp. (14 animals) |
| `controls.xlsx`, `disulfiram.xlsx` | Control and disulfiram-treated animals (separate animals, not paired) |

The four group files were split out of the original comparison workbooks with
`split_groups.py`.

## Code: tardigrade pipeline

| File | What it does |
|---|---|
| `gaitwave.py` | Core module for tardigrades (legs 1 to 3 in the wave, leg 4 reported separately). Samples leg phases at L2/R2 swing onsets, fits the wave, and computes circular features, direct pairwise offsets (Anderson 2024 method, matches the published values) and disruption measures. |
| `run_analysis.py` | Full pipeline for one workbook. Writes strides, per-animal summaries, pairwise offsets, disruption measures, an optional UMAP map and an optional mixed-model report. |
| `manifold_stats.py` | Fits, saves and projects UMAP maps; mixed models with a random intercept per animal and speed split into within-animal and between-animal parts. |
| `compare_species.py` | Pools several `strides.csv` files: speed paths, phase maps by group, a shared UMAP map, and group-by-speed mixed models. |
| `frame_manifold.py` | Frame-by-frame (DeAngelis-style) ring manifold. Rebuilds each leg's fore-aft position from step timing (stroke = step distance x duty) and embeds it with UMAP or PCA. |
| `horse_manifold.py` | Idealised horse gaits (walk, tölt, trot, pace, gallop) on the same axes; makes `fig6_horse_gaits.png`. |
| `split_groups.py` | Splits the group-comparison workbooks into the four group files above. |

### Typical run

```
python run_analysis.py exemplaris.xlsx out_exemplaris --species exemplaris --umap-fit exemplaris_umap.pkl
python run_analysis.py juveniles.xlsx out_juveniles --species juveniles --umap-model exemplaris_umap.pkl
python compare_species.py comparison out_exemplaris/strides.csv out_juveniles/strides.csv --umap-model exemplaris_umap.pkl
python frame_manifold.py exemplaris.xlsx frame_manifold_exemplaris --species exemplaris
```

Fit UMAP once on the reference group and project every other group onto that map. Use
the explicit coordinates (a, c, R, duty), not UMAP positions, for statistics.

## Code: any number of legs

| File | What it does |
|---|---|
| `legwave.py` | Generalised version of `gaitwave.py` for any body plan: biped, quadruped, hexapod, tardigrade, spider or any number of leg pairs. Any legs can be marked special (kept out of the wave fit but still reported, e.g. tardigrade leg 4 or spider forelegs). Also: per-segment offsets, direct pairwise offsets, disruption measures, frame-by-frame phases, a simulator for synthetic gaits, and `leg_membership()`, which tests from the data which legs are coupled to the rest. Timing can be taken from swing onsets or touchdowns. |
| `run_legwave.py` | Command-line runner for any step table. Name the body plan and which columns hold the clip, leg, touchdown and liftoff times. |
| `test_legwave.py` | Checks recovery of known gaits for bipeds through centipedes, gallop types, disruption detection and special-leg detection. |

```
python run_legwave.py exemplaris.xlsx out_lw --plan tardigrade --format step_timing
python run_legwave.py horses.csv out_horse --plan quadruped --event down \
    --clip trial --leg hoof --down on --up off
python test_legwave.py
```

On the *H. exemplaris* data, `legwave.py` reproduces `gaitwave.py`'s results to within
0.0001 cycle.

## Outputs

| File or folder | Contents |
|---|---|
| `out_exemplaris/` | Full `run_analysis.py` run on `exemplaris.xlsx`: `strides.csv` (one row per half-stride), `individuals.csv` (per animal), `pairwise.csv`, `pairwise_by_speed.png`, `umap.png`, `mixed_models.txt/.csv`, with JSON copies. |
| `exemplaris_umap.pkl` | UMAP model fitted on *H. exemplaris*; project other groups onto it with `--umap-model`. |
| `strides.csv`, `individuals.csv` (top level) | An earlier run, before UMAP and the mixed models were added. `out_exemplaris/` supersedes them. |
| `frame_manifold_exemplaris/` | Reconstructed per-frame positions, the embedding, and its figure. |
| `disruption_all_groups.csv` | Per-animal disruption measures for all five groups: analysable fraction, step-period variability, pauses, 1:1 lock failures, phase drift. |
| `leg_membership_exemplaris.csv` | Coupling of each leg to its neighbours. Leg 4 is flagged as weakly coupled to leg 3 but tightly coupled left to right. |
| `fig6_horse_gaits.png` | Idealised horse gaits on the tardigrade axes. |
| `fig7_bodyplans.png` | Simulated animals with different leg numbers on the same axes, with *H. exemplaris* data, plus frame-by-frame rings. |
| `umap_annotated.png` | Annotated UMAP map of *H. exemplaris* strides. |
| `deangelis_manifold_fly.png` | Reference figure from DeAngelis et al. 2019 (Drosophila), for comparison. |
| `wave_fit_R_explainer.html` | Interactive explainer for wave-fit R; open in a browser. |

## References

- Anderson EM et al. 2024. *PLOS ONE* 19(12): e0310738. Source of the *H. exemplaris* data and the pairwise-offset method.
- DeAngelis BD, Zavatone-Veth JA, Clark DA. 2019. The manifold structure of limb coordination in walking *Drosophila*. *eLife* 8: e46409.

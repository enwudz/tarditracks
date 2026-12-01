"""
run_legwave.py — run the leg-number-independent coordination analysis on any step table.

Examples
  # tardigrade workbook (step_timing tab)
  python run_legwave.py all_exemplaris.xlsx out_ex --plan tardigrade --format step_timing

  # any CSV: say which columns hold what
  python run_legwave.py horses.csv out_horse --plan quadruped --event down \
      --clip trial --leg hoof --down on --up off --animal horse --speed speed_bl

  # fly with 3 leg pairs labelled L1..L3/R1..R3, centipede with 21 pairs
  python run_legwave.py fly.csv out_fly --plan pairs:3 ...
  python run_legwave.py centipede.csv out_cent --plan pairs:21 ...

Plans: biped | quadruped (LF RF LH RH) | tardigrade | pairs:N | pairs:N:K (K rear pairs
outside the wave fit). --event up (swing onsets, tardigrade convention) or down
(footfalls, usual for vertebrates).

Writes strides.csv (one row per half-stride: theta per leg, a, c, R, per-segment
offsets, duty, speed), pairwise.csv, disruption.csv, frames.csv and wave_map.png.
"""
import argparse, os, warnings
import numpy as np, pandas as pd
import legwave as lw


def get_plan(s):
    if s == "biped": return lw.BodyPlan.biped()
    if s == "quadruped": return lw.BodyPlan.quadruped()
    if s == "tardigrade": return lw.BodyPlan.tardigrade()
    if s.startswith("pairs:"):
        p = s.split(":"); n = int(p[1]); k = int(p[2]) if len(p) > 2 else 0
        return lw.BodyPlan.pairs(n, exclude_rear=k)
    raise SystemExit(f"unknown plan {s}")


def wave_map(strides, path, title):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6, 5.5))
    a = strides["ipsi_lag"].fillna(0); c = strides["contra_offset"]
    sc = ax.scatter(a, c, c=strides["speed"] if strides["speed"].notna().any() else strides["wave_R"],
                    s=6, alpha=.5, cmap="viridis")
    plt.colorbar(sc, label="speed (BL/s)" if strides["speed"].notna().any() else "wave R")
    for lab, (x, y) in lw.LANDMARKS.items():
        ax.scatter(x, y, marker="x", c="k"); ax.text(x + .01, y + .01, lab.split(" (")[0], fontsize=7)
    ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="a: ipsilateral lag (cycles)",
           ylabel="c: contralateral offset (cycles)", title=title)
    plt.tight_layout(); plt.savefig(path, dpi=130); plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("table"); ap.add_argument("outdir")
    ap.add_argument("--plan", required=True)
    ap.add_argument("--format", choices=["step_timing", "generic"], default="generic")
    ap.add_argument("--sheet", default="step_timing")
    ap.add_argument("--event", choices=["up", "down"], default="up")
    for k in ("clip", "leg", "down", "up", "animal", "speed", "body_length"):
        ap.add_argument("--" + k.replace("_", "-"))
    ap.add_argument("--speed-is-bl", action="store_true")
    args = ap.parse_args()
    warnings.simplefilter("ignore")
    os.makedirs(args.outdir, exist_ok=True)
    plan = get_plan(args.plan)
    if args.table.endswith((".xlsx", ".xls")):
        raw = pd.read_excel(args.table, sheet_name=args.sheet)
    else:
        raw = pd.read_csv(args.table)
    if args.format == "step_timing":
        steps = lw.from_step_timing(raw)
    else:
        steps = lw.standardize(raw, clip=args.clip, leg=args.leg, down=args.down, up=args.up,
                               animal=args.animal, speed=args.speed, body_length=args.body_length,
                               speed_is_bl=args.speed_is_bl)
    missing = set(plan.all_legs) - set(steps.leg.unique())
    if missing:
        print("warning: no steps for legs", sorted(missing))
    strides = lw.analyse(steps, plan, event=args.event)
    strides.to_csv(os.path.join(args.outdir, "strides.csv"), index=False)
    lw.pairwise_offsets(steps, plan, event=args.event).to_csv(os.path.join(args.outdir, "pairwise.csv"), index=False)
    lw.disruption_metrics(steps, plan, strides, event=args.event).to_csv(os.path.join(args.outdir, "disruption.csv"), index=False)
    lw.frame_phases(steps, plan, event=args.event).to_csv(os.path.join(args.outdir, "frames.csv"), index=False)
    ok = strides["wave_R"].notna()
    wave_map(strides[ok], os.path.join(args.outdir, "wave_map.png"), f"{plan.name}: {ok.sum()} half-strides")
    print(f"{plan.name}: {len(steps)} steps, {ok.sum()} analysable half-strides")
    print(f"  a = {lw.circ_mean(strides.ipsi_lag):.3f}  c = {lw.circ_mean(strides.contra_offset):.3f}  "
          f"median R = {strides.wave_R.median():.3f}  median duty = {strides.duty.median():.2f}")


if __name__ == "__main__":
    main()

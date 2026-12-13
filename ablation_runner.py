#!/usr/bin/env python3
"""
Ablation runner for breaking-rainbow (PER / N-step diagnostic follow-up).

Why this exists
---------------
The 2026-12-10 diagnostic could not conclude causally: one run per step,
no fixed seeds. This runner executes the diagnostic's 3-run ablation plan
plus a shared baseline, at a reduced budget, with everything needed to
compare runs fairly:

  BASE  Dueling, uniform replay, N_STEP=1            (control)
  A     PER corrected: alpha=0.6, beta annealed over 2M samples,
        insertion priority recomputed from the tree (buffer patch)
  B     N-step clean: N_STEP=3, PER off, epsilon floor 0.01
  C     Conditional, only if B takes off: N_STEP=2 + corrected PER
        (proxy without Retrace, which is not implemented in the repo)

Common protocol (all runs): USE_C51=False (steps 2-4 predate C51; leaving
C51 on would confound the comparison), EPSILON_END=0.01,
EPSILON_DECAY_FRAMES=250000, 2,000,000 frames, evaluation on 30 episodes
every 50k frames, seeds 42 / 123 / 2026.

Decision criterion (from the diagnostic): a component is retained if it
improves the area under the mean evaluation curve (AUC), averaged over
the 3 seeds, against BASE. Not the best single episode.

Usage
-----
  python ablation_runner.py plan                 # print the plan, run nothing
  python ablation_runner.py run --stage 1        # seed 42 of BASE/A/B first
  python ablation_runner.py run --stage 2        # seeds 123/2026 of BASE/A/B
  python ablation_runner.py run --runs C         # conditional run C
  python ablation_runner.py aggregate            # AUC table from runs/*/eval.csv

Requires the train.py ablation patch (train-ablation.patch) on top of the
2026-12-10 eval-separation patch: it adds --set KEY=VALUE overrides,
--output-dir isolation and eval.csv / run_config.json logging.
"""

import argparse
import csv
import json
import math
import os
import statistics
import subprocess
import sys
import time

SEEDS = [42, 123, 2026]
FRAMES = 2_000_000
EVAL_EPISODES = 30
FPS_ESTIMATE = 375  # observed order of magnitude in the diagnostic

COMMON = {
    "USE_DOUBLE_DQN": True,
    "USE_DUELING": True,
    "USE_C51": False,
    "USE_NOISY_NETS": False,
    "EPSILON_START": 1.0,
    "EPSILON_END": 0.01,
    "EPSILON_DECAY_FRAMES": 250_000,
    "EVAL_INTERVAL": 50_000,
}

RUNS = {
    "BASE": {
        "label": "Dueling, uniform replay (control)",
        "overrides": {"USE_PER": False, "N_STEP": 1},
        "needs_buffer_patch": False,
    },
    "A": {
        "label": "PER corrected (alpha 0.6, beta over 2M, insertion fix)",
        "overrides": {
            "USE_PER": True,
            "N_STEP": 1,
            "PER_ALPHA": 0.6,
            "PER_BETA_START": 0.4,
            "PER_BETA_FRAMES": 2_000_000,
        },
        "needs_buffer_patch": True,
    },
    "B": {
        "label": "N-step clean (N=3, PER off, epsilon floor 0.01)",
        "overrides": {"USE_PER": False, "N_STEP": 3},
        "needs_buffer_patch": False,
    },
    "C": {
        "label": "Conditional: N=2 + corrected PER (no Retrace)",
        "overrides": {
            "USE_PER": True,
            "N_STEP": 2,
            "PER_ALPHA": 0.6,
            "PER_BETA_START": 0.4,
            "PER_BETA_FRAMES": 2_000_000,
        },
        "needs_buffer_patch": True,
    },
}


def fmt_value(v):
    if isinstance(v, bool):
        return "true" if v else "false"
    return str(v)


def run_dir(runs_root, run, seed):
    return os.path.join(runs_root, f"{run}_seed{seed}")


def build_command(run, seed, runs_root, python="python"):
    overrides = dict(COMMON)
    overrides.update(RUNS[run]["overrides"])
    cmd = [
        python, "train.py",
        "--seed", str(seed),
        "--frames", str(FRAMES),
        "--eval-episodes", str(EVAL_EPISODES),
        "--output-dir", run_dir(runs_root, run, seed),
        "--run-name", f"{run}_seed{seed}",
    ]
    for key in sorted(overrides):
        cmd += ["--set", f"{key}={fmt_value(overrides[key])}"]
    return cmd


def est_hours(n_runs):
    return n_runs * FRAMES / FPS_ESTIMATE / 3600.0


def selected(run_names, seeds):
    return [(r, s) for r in run_names for s in seeds]


def cmd_plan(args):
    plan = selected(["BASE", "A", "B"], SEEDS)
    print("Ablation plan — breaking-rainbow (PER / N-step)")
    print(f"Budget per run: {FRAMES:,} frames, eval {EVAL_EPISODES} episodes "
          f"every 50k, seeds {SEEDS}")
    print(f"Estimated time at ~{FPS_ESTIMATE} FPS: {est_hours(1):.1f} h/run, "
          f"{est_hours(len(plan)):.1f} h for BASE+A+B (9 runs), "
          f"+{est_hours(3):.1f} h if run C is triggered.\n")
    for name in ["BASE", "A", "B", "C"]:
        r = RUNS[name]
        patch = " [requires PER insertion patch]" if r["needs_buffer_patch"] else ""
        print(f"{name:5s} {r['label']}{patch}")
    print("\nStaged order (interleaved seeds, early signal first):")
    print("  Stage 1: seed 42 of BASE, A, B     (~4.4 h) -> interim AUC read")
    print("  Stage 2: seeds 123, 2026 of BASE, A, B (~8.9 h)")
    print("  Stage 3: run C, only if B beats BASE on AUC")
    print("\nExample command (BASE, seed 42):")
    print("  " + " ".join(build_command("BASE", 42, args.runs_root)))
    print("\nDecision criterion: retain a component if its mean AUC over "
          "3 seeds beats BASE. Best-episode scores do not count.")
    return 0


def cmd_run(args):
    if args.stage == 1:
        plan = selected(["BASE", "A", "B"], [42])
    elif args.stage == 2:
        plan = selected(["BASE", "A", "B"], [123, 2026])
    else:
        plan = selected(args.runs.split(","), SEEDS)
    for run, seed in plan:
        out = run_dir(args.runs_root, run, seed)
        done_marker = os.path.join(out, "run_config.json")
        eval_csv = os.path.join(out, "eval.csv")
        if os.path.exists(eval_csv) and _eval_rows(eval_csv) >= FRAMES // 50_000:
            print(f"[skip] {run} seed {seed}: eval.csv already complete")
            continue
        cmd = build_command(run, seed, args.runs_root, python=args.python)
        print(f"[run] {run} seed {seed}: {' '.join(cmd)}", flush=True)
        if args.dry_run:
            continue
        os.makedirs(out, exist_ok=True)
        t0 = time.time()
        proc = subprocess.run(cmd)
        print(f"[done] {run} seed {seed} rc={proc.returncode} "
              f"in {(time.time()-t0)/3600:.2f} h", flush=True)
        if proc.returncode != 0:
            print("Stopping: fix the failure before launching more runs.",
                  file=sys.stderr)
            return proc.returncode
    return 0


def _eval_rows(path):
    try:
        with open(path, newline="") as f:
            return sum(1 for _ in csv.DictReader(f))
    except OSError:
        return 0


def read_eval_csv(path):
    """Return sorted [(step, mean, std)] from an eval.csv written by train.py."""
    rows = []
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            rows.append((int(row["step"]), float(row["eval_mean"]),
                         float(row["eval_std"])))
    return sorted(rows)


def auc_normalized(rows):
    """Trapezoidal AUC of eval_mean vs step, divided by the step span.

    Equivalent to the time-averaged evaluation score. Returns None with
    fewer than 2 points.
    """
    if len(rows) < 2:
        return None
    area = 0.0
    for (x0, y0, _), (x1, y1, _) in zip(rows, rows[1:]):
        area += (x1 - x0) * (y0 + y1) / 2.0
    span = rows[-1][0] - rows[0][0]
    return area / span if span > 0 else None


def summarize_run(rows):
    means = [m for _, m, _ in rows]
    return {
        "n_eval": len(rows),
        "auc": auc_normalized(rows),
        "final": means[-1] if means else None,
        "last5_mean": statistics.fmean(means[-5:]) if means else None,
        "best": max(means) if means else None,
    }


def cmd_aggregate(args):
    per_run = {}
    for run in RUNS:
        per_run[run] = []
        for seed in SEEDS:
            path = os.path.join(run_dir(args.runs_root, run, seed), "eval.csv")
            if os.path.exists(path):
                s = summarize_run(read_eval_csv(path))
                s["seed"] = seed
                per_run[run].append(s)
    print(f"{'run':6s} {'seeds':>5s} {'AUC mean':>9s} {'AUC std':>8s} "
          f"{'final':>8s} {'last5':>8s} {'best':>8s}")
    base_auc = None
    verdicts = {}
    for run in ["BASE", "A", "B", "C"]:
        entries = [e for e in per_run[run] if e["auc"] is not None]
        if not entries:
            print(f"{run:6s} {'-':>5s}   (no completed runs yet)")
            continue
        aucs = [e["auc"] for e in entries]
        auc_mean = statistics.fmean(aucs)
        auc_std = statistics.stdev(aucs) if len(aucs) > 1 else 0.0
        if run == "BASE":
            base_auc = auc_mean
        finals = statistics.fmean(e["final"] for e in entries)
        last5 = statistics.fmean(e["last5_mean"] for e in entries)
        best = statistics.fmean(e["best"] for e in entries)
        print(f"{run:6s} {len(entries):>5d} {auc_mean:9.1f} {auc_std:8.1f} "
              f"{finals:8.1f} {last5:8.1f} {best:8.1f}")
        if base_auc is not None and run != "BASE":
            verdicts[run] = auc_mean - base_auc
    print()
    if base_auc is None:
        print("BASE not complete: no verdict yet.")
    else:
        for run, delta in verdicts.items():
            word = "RETAIN (AUC above BASE)" if delta > 0 else "do not retain"
            print(f"{run}: AUC delta vs BASE = {delta:+.1f} -> {word}")
        if "B" in verdicts:
            trigger = verdicts["B"] > 0
            print(f"Run C trigger (B beats BASE on AUC): "
                  f"{'YES - launch C' if trigger else 'no'}")
    print("\nReminder: verdicts on fewer than 3 seeds are interim. "
          "The diagnostic criterion is the 3-seed mean AUC.")
    return 0


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    p.add_argument("--runs-root", default="runs")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("plan")
    pr = sub.add_parser("run")
    pr.add_argument("--stage", type=int, choices=[1, 2], default=None)
    pr.add_argument("--runs", default="BASE,A,B")
    pr.add_argument("--python", default="python")
    pr.add_argument("--dry-run", action="store_true")
    sub.add_parser("aggregate")
    args = p.parse_args()
    return {"plan": cmd_plan, "run": cmd_run,
            "aggregate": cmd_aggregate}[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())

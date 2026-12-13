#!/usr/bin/env python3
"""Tests for the breaking-rainbow ablation pack.

Run from the pack directory:  python tests/test_ablation_pack.py
Covers: --set parsing, AUC aggregation math, PER insertion-priority fix
(old monotone behaviour vs recomputed behaviour). Stdlib + numpy only.
"""

import ast
import csv
import importlib.util
import os
import sys
import tempfile

PACK = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PACK)

import ablation_runner as ar  # noqa: E402

FAILURES = []


def check(name, cond):
    print(("PASS " if cond else "FAIL ") + name)
    if not cond:
        FAILURES.append(name)


# --- 1. AUC math -----------------------------------------------------------
rows = [(50_000, 0.0, 1.0), (100_000, 100.0, 1.0)]
check("AUC of 0->100 ramp is 50", ar.auc_normalized(rows) == 50.0)
rows = [(50_000, 10.0, 1.0), (100_000, 10.0, 1.0), (150_000, 40.0, 1.0)]
# area = 50k*10 + 50k*25 = 1_750_000 ; span 100k -> 17.5
check("AUC trapezoid", ar.auc_normalized(rows) == 17.5)
check("AUC single point is None", ar.auc_normalized([(1, 5.0, 0.0)]) is None)

# --- 2. Aggregate verdict on synthetic runs --------------------------------
with tempfile.TemporaryDirectory() as tmp:
    def write_eval(run, seed, means):
        d = os.path.join(tmp, f"{run}_seed{seed}")
        os.makedirs(d)
        with open(os.path.join(d, "eval.csv"), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["step", "eval_mean", "eval_std",
                        "eval_episodes", "eval_epsilon", "seed"])
            for i, m in enumerate(means):
                w.writerow([(i + 1) * 50_000, m, 5.0, 30, 0.001, seed])

    for seed in ar.SEEDS:
        write_eval("BASE", seed, [10, 20, 30])      # AUC 20
        write_eval("B", seed, [10, 40, 70])          # AUC 40 -> beats BASE
        write_eval("A", seed, [5, 15, 25])           # AUC 15 -> below BASE

    class Args:
        runs_root = tmp
    import io
    from contextlib import redirect_stdout
    buf = io.StringIO()
    with redirect_stdout(buf):
        rc = ar.cmd_aggregate(Args())
    out = buf.getvalue()
    check("aggregate rc=0", rc == 0)
    check("aggregate: B retained", "B: AUC delta vs BASE = +20.0" in out)
    check("aggregate: A not retained", "A: AUC delta vs BASE = -5.0" in out)
    check("aggregate: C trigger YES", "Run C trigger (B beats BASE on AUC): YES" in out)

# --- 3. Runner command construction ----------------------------------------
cmd = ar.build_command("B", 42, "runs")
joined = " ".join(cmd)
check("B command sets N_STEP=3", "--set N_STEP=3" in joined)
check("B command sets USE_PER=false", "--set USE_PER=false" in joined)
check("B command isolates output", "--output-dir runs/B_seed42" in joined)
check("all runs disable C51", "--set USE_C51=false" in joined)
cmd_a = " ".join(ar.build_command("A", 123, "runs"))
check("A command anneals beta over 2M", "--set PER_BETA_FRAMES=2000000" in cmd_a)
check("A command alpha 0.6", "--set PER_ALPHA=0.6" in cmd_a)

# --- 4. --set parsing (extracted from train-ablation.patch target) ---------
train_src_path = os.environ.get("TRAIN_ABLATION_SRC")
if train_src_path and os.path.exists(train_src_path):
    tree = ast.parse(open(train_src_path).read())
    ns = {}
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in (
                "parse_set_value", "apply_set_overrides"):
            exec(compile(ast.Module(body=[node], type_ignores=[]),
                         train_src_path, "exec"), ns)

    class Cfg:
        USE_PER = True
        N_STEP = 1
        PER_ALPHA = 0.5
        ENV_NAME = "ALE/Breakout-v5"

    cfg = Cfg()
    applied = ns["apply_set_overrides"](
        cfg, ["USE_PER=false", "N_STEP=3", "PER_ALPHA=0.6",
              "ENV_NAME=ALE/Pong-v5"])
    check("--set bool", cfg.USE_PER is False)
    check("--set int", cfg.N_STEP == 3)
    check("--set float", cfg.PER_ALPHA == 0.6)
    check("--set str", cfg.ENV_NAME == "ALE/Pong-v5")
    check("--set applied dict", applied["N_STEP"] == 3)
    try:
        ns["apply_set_overrides"](cfg, ["USE_PERR=false"])
        check("--set unknown key raises", False)
    except SystemExit:
        check("--set unknown key raises", True)
else:
    print("SKIP --set parsing (set TRAIN_ABLATION_SRC to train_ablation.py)")

# --- 5. PER insertion-priority fix -----------------------------------------
buf_dir = os.environ.get("BUFFER_TEST_DIR")
if buf_dir and os.path.isdir(buf_dir):
    sys.path.insert(0, buf_dir)
    import importlib
    pkg = importlib.import_module("src")
    orig = importlib.import_module("src.prioritized_replay_buffer_original")
    new = importlib.import_module("src.prioritized_replay_buffer_patched")

    def exercise(mod):
        buf = mod.PrioritizedReplayBuffer(capacity=64, alpha=0.6,
                                          beta_start=0.4,
                                          beta_frames=1000)
        for i in range(8):
            buf.push(i, 0, 0.0, i + 1, False)
        leaf = lambda i: buf.capacity - 1 + i  # noqa: E731
        # One early spike, then every priority collapses to a small error.
        buf.update_priorities([leaf(0)], [1000.0])
        spike = buf.max_priority
        for _ in range(150):
            buf.update_priorities([leaf(i) for i in range(8)],
                                  [0.01] * 8)
        return spike, buf.max_priority

    spike_old, final_old = exercise(orig)
    spike_new, final_new = exercise(new)
    expected_small = (0.01 + 1e-6) ** 0.6
    check("old buffer: max stays at spike (monotone)",
          abs(final_old - spike_old) < 1e-9 and spike_old > 10)
    check("new buffer: max recomputed down after collapse",
          abs(final_new - expected_small) < 1e-6)
    check("new buffer: spike no longer dominates insertion",
          final_new < spike_old / 100)
else:
    print("SKIP PER buffer test (set BUFFER_TEST_DIR)")

print()
if FAILURES:
    print(f"{len(FAILURES)} FAILURE(S): {FAILURES}")
    raise SystemExit(1)
print("All ablation pack tests passed.")

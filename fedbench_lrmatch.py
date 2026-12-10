#!/usr/bin/env python3
"""Revision experiments for Reviewer 4 (and Reviewer 3, comment 6).

Addresses Reviewer 4 comment 2 and Reviewer 3 comment 6: in the submitted version the three
FedSAA variants were tuned independently, so the retention comparison in Preset A confounds the
retention space with the learning rate (Table IV: 3e-3 for FedSAA, 3e-4 for FedSAA-U and for
FedSAA with rho = 0). This script completes the grid

    {Preset A, Preset B} x {fedsaa, fedsaa_r0, fedsaa_u} x {3e-4, 3e-3}

at 10 seeds, 200 rounds, linear adapter, so that FedSAA, FedSAA-U and FedSAA (rho = 0) can be
compared at a common learning rate.

Run it from the directory that holds fedbench_train.py, fedbench_analyze.py, feats/ and results/:

    python fedbench_lrmatch.py --feats feats --results results --budget-min 400

Six of the twelve cells already exist in results/runs.jsonl and are reused, so about 60 new runs
remain (roughly 2 to 2.5 h on a Kaggle CPU). The script is resumable: run it again and it
continues. It appends only to results/runs_lrmatch.jsonl and never modifies runs.jsonl.

Output:
  results/runs_lrmatch.jsonl   new run records, same schema as runs.jsonl, stage "lrmatch"
  analysis/T_lrmatch.csv       per-cell means and SDs
  analysis/T_lrmatch_pairs.csv paired contrasts at each matched learning rate
  stdout                       the table to paste into the manuscript
"""
import argparse
import json
import os
import time

import numpy as np

import fedbench_train as fb
import fedbench_analyze as fa

VARIANTS = ["fedsaa", "fedsaa_r0", "fedsaa_u"]
LRS = [3e-4, 3e-3]
PRESETS = ["A", "B"]
ADAPTER = "linear"
NAME = {"fedsaa": "FedSAA", "fedsaa_r0": "FedSAA (rho = 0)", "fedsaa_u": "FedSAA-U"}

# published Table VI values, used only as a self-check that this script reproduces the paper
PUBLISHED = {("A", "fedsaa"): 72.70, ("A", "fedsaa_r0"): 73.50, ("A", "fedsaa_u"): 73.52,
             ("B", "fedsaa"): 79.56, ("B", "fedsaa_r0"): 79.56, ("B", "fedsaa_u"): 79.98}


def selected_acc(rec):
    """Test accuracy (%) at the validation-selected round: the round of highest client-averaged
    validation accuracy, ties resolved to the earliest round. This is the paper's primary metric."""
    val = np.asarray(rec["val_curve"], float)
    t = int(np.argmax(val))          # argmax returns the first maximum -> earliest round
    return float(rec["test_curve"][t]) * 100.0, t + 1


def load_records(results):
    """All linear-adapter FedSAA-variant records, from runs.jsonl and runs_lrmatch.jsonl."""
    recs = []
    for name in ("runs.jsonl", "runs_lrmatch.jsonl"):
        path = os.path.join(results, name)
        if not os.path.exists(path):
            continue
        with open(path) as fh:
            for line in fh:
                if not line.strip():
                    continue
                r = json.loads(line)
                if (r.get("adapter") == ADAPTER and r.get("strategy") in VARIANTS
                        and r.get("stage") in ("main", "lrmatch")):
                    recs.append(r)
    return recs


def cell_index(recs):
    """(preset, strategy, lr_rounded) -> {seed: record}"""
    idx = {}
    for r in recs:
        key = (r["preset"], r["strategy"], float(f'{r["lr"]:g}'))
        idx.setdefault(key, {})[r["seed"]] = r
    return idx


def self_check(idx, seeds):
    """Recompute the published Table VI means from the saved curves. Run before any training:
    if these do not match, the primary metric here differs from the paper's and the sweep is moot."""
    bad = 0
    print("\nSelf-check against the published Table VI (the independently tuned cells):")
    tuned_lr = {("A", "fedsaa"): 3e-3, ("A", "fedsaa_r0"): 3e-4, ("A", "fedsaa_u"): 3e-4,
                ("B", "fedsaa"): 3e-3, ("B", "fedsaa_r0"): 3e-3, ("B", "fedsaa_u"): 3e-4}
    for (preset, st), lr in tuned_lr.items():
        have = idx.get((preset, st, float(f"{lr:g}")), {})
        if len(have) < len(seeds):
            print(f"  {preset} {NAME[st]:18s} incomplete ({len(have)}/{len(seeds)} seeds)")
            bad += 1
            continue
        v = np.array([selected_acc(have[s])[0] for s in seeds])
        pub = PUBLISHED[(preset, st)]
        ok = abs(v.mean() - pub) < 0.05
        bad += 0 if ok else 1
        print(f"  {preset} {NAME[st]:18s} recomputed {v.mean():6.2f}  published {pub:6.2f}  "
              f"{'ok' if ok else 'MISMATCH'}")
    return bad



def budget_table(results, out, seeds):
    """Reviewer 4, comment 3: for each fixed budget, test accuracy at the BEST VALIDATION CHECKPOINT
    WITHIN that budget, beside the accuracy at the budget's final round. Pure reanalysis of the saved
    curves in runs.jsonl -- no training. Covers every strategy of the linear adapter."""
    recs = []
    path = os.path.join(results, "runs.jsonl")
    if not os.path.exists(path):
        print("\nbudget table: runs.jsonl not found, skipped")
        return
    with open(path) as fh:
        for line in fh:
            if line.strip():
                r = json.loads(line)
                if r.get("stage") == "main" and r.get("adapter") == ADAPTER:
                    recs.append(r)
    by = {}
    for r in recs:
        by.setdefault((r["preset"], r["strategy"]), {})[r["seed"]] = r
    budgets = (40, 100, 200)
    rows = []
    print("\nAccuracy at fixed budgets: at the final round of the budget (as in Table X) and at the"
          "\nbest validation checkpoint within the budget (Reviewer 4, comment 3).")
    for preset in PRESETS:
        print(f"\nPreset {preset}")
        print(f"   {'strategy':20s}" + "".join(f"{'r'+str(b):>8s}{'sel':>8s}" for b in budgets))
        for (p_, st), have in sorted(by.items()):
            if p_ != preset or len(have) < len(seeds):
                continue
            cells = []
            row = {"preset": preset, "strategy": st}
            for b in budgets:
                fin, sel = [], []
                for s in seeds:
                    rec = have[s]
                    val = np.asarray(rec["val_curve"], float)[:b]
                    test = np.asarray(rec["test_curve"], float)[:b]
                    fin.append(test[-1] * 100)
                    sel.append(test[int(np.argmax(val))] * 100)
                row[f"final_{b}"] = float(np.mean(fin))
                row[f"selected_{b}"] = float(np.mean(sel))
                row[f"selected_sd_{b}"] = float(np.std(sel, ddof=1))
                cells.append(f"{np.mean(fin):8.2f}{np.mean(sel):8.2f}")
            print(f"   {st:20s}" + "".join(cells))
            rows.append(row)
    if rows:
        import csv
        fn_ = os.path.join(out, "T_budget_selected.csv")
        with open(fn_, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
        print(f"\nwritten: {fn_}")



def _resize(split, newn):
    """Shrink a Split to newn rows per client, keeping n and valid consistent."""
    newn = np.minimum(np.asarray(newn, int), split.n)
    valid = np.zeros_like(split.valid)
    for c, k in enumerate(newn):
        valid[c, :k] = True
    split.n, split.valid = newn, valid
    return split


def size_matched(feats, results, out, seeds):
    """Reviewer 4, comment 1: Preset A re-run with Preset B's per-client training and validation set
    sizes, so that specialty composition and client size are no longer varied together. Strategies:
    local-only, FedAvg and the specialty oracle, at the learning rates already selected for Preset A."""
    jl = os.path.join(results, "runs_sizematch.jsonl")
    strategies = ["local", "fedavg", "oracle"]
    sel_path = os.path.join(results, "selected_configs.json")
    if not os.path.exists(sel_path):
        print("\nsize-matched run: selected_configs.json not found, skipped")
        return
    sel = json.load(open(sel_path))
    lrs = {st: float(sel[f"A|{ADAPTER}|{st}"]["lr"]) for st in strategies}

    have = {}
    if os.path.exists(jl):
        with open(jl) as fh:
            for line in fh:
                if line.strip():
                    r = json.loads(line)
                    have.setdefault(r["strategy"], {})[r["seed"]] = r
    todo = [(st, [s for s in seeds if s not in have.get(st, {})]) for st in strategies]
    todo = [(st, m) for st, m in todo if m]
    print(f"\nsize-matched Preset A (Preset B client sizes): {sum(len(m) for _, m in todo)} runs to do")

    if todo:
        metaA, spA = fb.load_preset(os.path.join(feats, "preset_A.npz"))
        _, spB = fb.load_preset(os.path.join(feats, "preset_B.npz"))
        _resize(spA["tr"], spB["tr"].n)
        _resize(spA["va"], spB["va"].n)
        print("   train sizes per client:", spA["tr"].n.tolist())
        print("   val   sizes per client:", spA["va"].n.tolist())
        for st, missing in todo:
            t0 = time.time()
            replicas = [(s, lrs[st], 0.0) for s in missing]
            outs, _ = fb.run_batch(metaA, spA, ADAPTER, st, replicas,
                                   rounds=fb.ROUNDS, checkpoints=fb.CHECKPOINTS, keep=False)
            sec = (time.time() - t0) / len(replicas)
            with open(jl, "a") as fh:
                for (s, lr, _mu), res in zip(replicas, outs):
                    fh.write(json.dumps({
                        "key": fb.key_of("sizematch", "A_sizeB", ADAPTER, st, s, lr, 0.0),
                        "stage": "sizematch", "preset": "A_sizeB", "adapter": ADAPTER, "strategy": st,
                        "seed": s, "lr": lr, "mu": 0.0, "rounds": fb.ROUNDS, "sec": sec,
                        "checkpoints": {str(t): v for t, v in res["checkpoints"].items()},
                        "test_curve": res["test_curve"], "val_curve": res["val_curve"],
                        "energy_curve": None}) + "\n")
            print(f"   {st}: {len(replicas)} runs, lr={lrs[st]:g}, {sec:.0f} s/run", flush=True)
        have = {}
        with open(jl) as fh:
            for line in fh:
                if line.strip():
                    r = json.loads(line)
                    have.setdefault(r["strategy"], {})[r["seed"]] = r

    if any(len(have.get(st, {})) < len(seeds) for st in strategies):
        print("   incomplete, no table")
        return
    vals = {st: np.array([selected_acc(have[st][s])[0] for s in seeds]) for st in strategies}
    print("\nSize-matched Preset A, test accuracy (%) at the validation-selected round:")
    for st in strategies:
        print(f"   {st:10s} {vals[st].mean():6.2f} +/- {vals[st].std(ddof=1):.2f}")
    print("\n   Transfer gains over local-only (points), with the published full-size values:")
    published = {"fedavg": (-0.85, +2.16), "oracle": (+1.98, +1.82)}
    rows = []
    fam = [fa.paired(vals[st], vals["local"]) for st in ("fedavg", "oracle")]
    for (st, res), p in zip(zip(("fedavg", "oracle"), fam), fa.holm([f["p_t"] for f in fam])):
        a_full, b_full = published[st]
        print(f"   {st:8s} size-matched A {res['diff']:+.2f} [{res['ci_lo']:+.2f}, {res['ci_hi']:+.2f}]"
              f"  Holm p {p:.3f}   |  full A {a_full:+.2f}   full B {b_full:+.2f}")
        rows.append({"strategy": st, "diff": res["diff"], "ci_lo": res["ci_lo"], "ci_hi": res["ci_hi"],
                     "p_holm": p, "n": res["n"], "same_sign": res["same_sign"],
                     "published_full_A": a_full, "published_full_B": b_full})
    if rows:
        import csv
        fn_ = os.path.join(out, "T_sizematched.csv")
        with open(fn_, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
        print(f"\nwritten: {fn_}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--feats", default="feats")
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default="analysis")
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--budget-min", type=float, default=400.0)
    ap.add_argument("--check-only", action="store_true",
                    help="run the self-check against the published Table VI and exit (seconds)")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    seeds = list(fb.MAIN_SEEDS[:args.seeds])
    jl_new = os.path.join(args.results, "runs_lrmatch.jsonl")

    idx = cell_index(load_records(args.results))
    todo = []
    for preset in PRESETS:
        for st in VARIANTS:
            for lr in LRS:
                have = idx.get((preset, st, float(f"{lr:g}")), {})
                missing = [s for s in seeds if s not in have]
                if missing:
                    todo.append((preset, st, lr, missing))
    bad = self_check(idx, seeds)
    if bad:
        print("\n*** the self-check did not reproduce the published means. Stop and check that this\n"
              "    results/ directory is the one behind the submitted tables before running the sweep.\n", flush=True)
    if args.check_only:
        budget_table(args.results, args.out, seeds)
        return

    print(f"grid: {len(PRESETS) * len(VARIANTS) * len(LRS)} cells x {len(seeds)} seeds")
    print(f"to run: {len(todo)} cells, {sum(len(m) for _, _, _, m in todo)} runs", flush=True)

    if todo:
        data = {p: fb.load_preset(os.path.join(args.feats, f"preset_{p}.npz")) for p in PRESETS}
        t_start = time.time()
        for n, (preset, st, lr, missing) in enumerate(todo, 1):
            if (time.time() - t_start) / 60 > args.budget_min:
                print("time budget reached; run the same command again to continue.", flush=True)
                break
            meta, sp = data[preset]
            t0 = time.time()
            replicas = [(s, lr, 0.0) for s in missing]
            outs, _ = fb.run_batch(meta, sp, ADAPTER, st, replicas,
                                   rounds=fb.ROUNDS, checkpoints=fb.CHECKPOINTS, keep=False)
            sec = (time.time() - t0) / len(replicas)
            with open(jl_new, "a") as fh:
                for (s, _lr, _mu), res in zip(replicas, outs):
                    rec = {"key": fb.key_of("lrmatch", preset, ADAPTER, st, s, lr, 0.0),
                           "stage": "lrmatch", "preset": preset, "adapter": ADAPTER, "strategy": st,
                           "seed": s, "lr": lr, "mu": 0.0, "rounds": fb.ROUNDS,
                           "local_epochs": fb.LOCAL_EPOCHS, "rank": fb.RANK, "alpha": fb.ALPHA,
                           "tau": fb.TAU, "lam": fb.LAM, "rho": fb.RHO, "sec": sec,
                           "checkpoints": {str(t): v for t, v in res["checkpoints"].items()},
                           "test_curve": res["test_curve"], "val_curve": res["val_curve"],
                           "energy_curve": res["energy_curve"] or None}
                    fh.write(json.dumps(rec) + "\n")
            print(f"[{n}/{len(todo)}] {preset} {st} lr={lr:g}: {len(replicas)} runs, {sec:.0f} s/run",
                  flush=True)
        idx = cell_index(load_records(args.results))

    # ---------------------------------------------------------------- matched-lr table
    rows, pairs = [], []
    print("\nMatched-learning-rate comparison, test accuracy (%) at the validation-selected round:")
    for preset in PRESETS:
        for lr in LRS:
            vals, ok = {}, True
            for st in VARIANTS:
                have = idx.get((preset, st, float(f"{lr:g}")), {})
                if len(have) < len(seeds):
                    ok = False; break
                vals[st] = np.array([selected_acc(have[s])[0] for s in seeds])
            if not ok:
                print(f"\nPreset {preset}, lr = {lr:g}: incomplete, skipped"); continue
            print(f"\nPreset {preset}, lr = {lr:g}")
            for st in VARIANTS:
                v = vals[st]
                print(f"   {NAME[st]:18s} {v.mean():6.2f} +/- {v.std(ddof=1):.2f}")
                rows.append({"preset": preset, "lr": lr, "strategy": st,
                             "mean": v.mean(), "sd": v.std(ddof=1), "n": len(v)})
            fam = []
            for a, b in (("fedsaa_u", "fedsaa"), ("fedsaa_r0", "fedsaa"), ("fedsaa_u", "fedsaa_r0")):
                res = fa.paired(vals[a], vals[b])
                res.update(preset=preset, lr=lr, a=a, b=b)
                fam.append(res)
            for r, p in zip(fam, fa.holm([f["p_t"] for f in fam])):
                r["p_holm"] = p
                print(f"   {NAME[r['a']]} - {NAME[r['b']]}: {r['diff']:+.2f} "
                      f"[{r['ci_lo']:+.2f}, {r['ci_hi']:+.2f}], Holm p {p:.3f}, "
                      f"same sign {r['same_sign']}/{r['n']}")
            pairs.extend(fam)

    if rows:
        import csv
        with open(os.path.join(args.out, "T_lrmatch.csv"), "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
        with open(os.path.join(args.out, "T_lrmatch_pairs.csv"), "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(pairs[0])); w.writeheader(); w.writerows(pairs)
        print(f"\nwritten: {args.out}/T_lrmatch.csv and {args.out}/T_lrmatch_pairs.csv")

    budget_table(args.results, args.out, seeds)
    size_matched(args.feats, args.results, args.out, seeds)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Revision experiments for Reviewer 5, part B.  Two parts, selected with --part.

  --part wd     comment 10.  Local training used no weight decay and no dropout, so its overfitting
                and its weak showing at a fixed budget may be an artefact of leaving it
                unregularized. We add decoupled weight decay to the adapter and the classifier and
                retune the learning rate AND the weight decay jointly on validation data, with
                wd = 0 in the grid so the published setting is inside the search space. Strategies:
                local-only, FedAvg, the specialty oracle, both presets.

  --part sweep  comment 7.  The claim that the mix of specialties decides whether federation helps
                rests on two hand-picked federations. The ten MedMNIST subsets already cached as
                features admit C(10,5) = 252 five-specialty federations. We draw eight of them at
                random (excluding the two used in the paper), tune the learning rate on one seed and
                run local-only, FedAvg and the specialty oracle over five seeds in each.

Run from the directory holding fedbench_train.py, fedbench_analyze.py, feats/ and results/:

    python fedbench_r5b.py --part wd     --feats feats --results results --out analysis
    python fedbench_r5b.py --part sweep  --feats feats --results results --out analysis

Resumable: records are appended to results/runs_r5wd.jsonl and results/runs_r5sweep.jsonl.
runs.jsonl is never modified.
"""
import argparse
import csv
import itertools
import json
import os
import time

import numpy as np

import fedbench_train as fb
import fedbench_analyze as fa

ADAPTER = "linear"
BASE = ["local", "fedavg", "oracle"]
WD_GRID = (0.0, 1e-4, 1e-3, 1e-2)
DECAYED = ("W", "A", "B")       # biases are not decayed
SWEEP_N = 8
SWEEP_SEEDS = 5
SWEEP_LRS = (3e-4, 3e-3)


def selected_acc(rec):
    val = np.asarray(rec["val_curve"], float)
    t = int(np.argmax(val))
    return float(rec["test_curve"][t]) * 100.0, t + 1


def read_jsonl(path):
    if not os.path.exists(path):
        return []
    with open(path) as fh:
        return [json.loads(l) for l in fh if l.strip()]


def append_rec(path, rec):
    with open(path, "a") as fh:
        fh.write(json.dumps(rec) + "\n")


# ------------------------------------------------------------------ decoupled weight decay
WD = 0.0
_OrigAdam = fb.Adam


class AdamW(_OrigAdam):
    """Adam with decoupled weight decay on the adapter factors and the classifier weights."""

    def step(self, P, G, masks):
        if WD:
            for k in DECAYED:
                mk = masks.get(k)
                if mk is None or not mk.any():
                    continue
                ex = (1,) * (P[k].ndim - 2)
                lr = self.lr.reshape(self.lr.shape + ex)
                P[k] -= (lr * np.float32(WD)) * mk.reshape(mk.shape + ex) * P[k]
        super().step(P, G, masks)


fb.Adam = AdamW


def run_cell(meta, sp, strategy, replicas, wd, rounds, checkpoints):
    """One batch at a fixed weight decay."""
    global WD
    WD = float(wd)
    try:
        return fb.run_batch(meta, sp, ADAPTER, strategy, replicas,
                            rounds=rounds, checkpoints=checkpoints, keep=False)[0]
    finally:
        WD = 0.0


# ------------------------------------------------------------------ part: weight decay
def part_wd(feats, results, out, seeds, presets):
    jl = os.path.join(results, "runs_r5wd.jsonl")
    done = {r["key"]: r for r in read_jsonl(jl)}
    data = {p: fb.load_preset(os.path.join(feats, f"preset_{p}.npz")) for p in presets}

    # ---- stage 1: joint (lr, wd) tuning on one seed
    print("\ncomment 10, stage 1: joint learning-rate and weight-decay tuning", flush=True)
    for preset in presets:
        meta, sp = data[preset]
        for st in BASE:
            for lr in fb.LR_GRID:
                for wd in WD_GRID:
                    key = f"wdtune|{preset}|{ADAPTER}|{st}|{fb.TUNE_SEED}|{lr:g}|{wd:g}"
                    if key in done:
                        continue
                    t0 = time.time()
                    outs = run_cell(meta, sp, st, [(fb.TUNE_SEED, lr, 0.0)], wd,
                                    fb.TUNE_ROUNDS, fb.TUNE_CHECKPOINTS)
                    score = float(np.mean([outs[0]["checkpoints"][t]["val_acc_eq"]
                                           for t in fb.TUNE_CHECKPOINTS]))
                    rec = {"key": key, "stage": "wdtune", "preset": preset, "adapter": ADAPTER,
                           "strategy": st, "seed": fb.TUNE_SEED, "lr": lr, "mu": 0.0, "wd": wd,
                           "val_score": score, "sec": time.time() - t0,
                           "test_curve": outs[0]["test_curve"], "val_curve": outs[0]["val_curve"],
                           "checkpoints": {str(t): v for t, v in outs[0]["checkpoints"].items()},
                           "energy_curve": None}
                    append_rec(jl, rec)
                    done[key] = rec
                    print(f"   {preset} {st:8s} lr={lr:g} wd={wd:g}: val {score:.4f}"
                          f" ({rec['sec']:.0f}s)", flush=True)

    best = {}
    for r in read_jsonl(jl):
        if r["stage"] != "wdtune":
            continue
        k = (r["preset"], r["strategy"])
        if k not in best or r["val_score"] > best[k][0]:
            best[k] = (r["val_score"], r["lr"], r["wd"])
    print("\n   selected (lr, wd) per cell:")
    for k in sorted(best):
        print(f"      {k[0]} {k[1]:8s} lr={best[k][1]:g}  wd={best[k][2]:g}")

    # ---- stage 2: ten seeds at the selected setting
    print("\ncomment 10, stage 2: ten seeds at the selected weight decay", flush=True)
    for preset in presets:
        meta, sp = data[preset]
        for st in BASE:
            _, lr, wd = best[(preset, st)]
            missing = [s for s in seeds
                       if f"wdmain|{preset}|{ADAPTER}|{st}|{s}|{lr:g}|{wd:g}" not in done]
            if not missing:
                continue
            t0 = time.time()
            outs = run_cell(meta, sp, st, [(s, lr, 0.0) for s in missing], wd,
                            fb.ROUNDS, fb.CHECKPOINTS)
            sec = (time.time() - t0) / len(missing)
            for s, res in zip(missing, outs):
                key = f"wdmain|{preset}|{ADAPTER}|{st}|{s}|{lr:g}|{wd:g}"
                rec = {"key": key, "stage": "wdmain", "preset": preset, "adapter": ADAPTER,
                       "strategy": st, "seed": s, "lr": lr, "mu": 0.0, "wd": wd, "sec": sec,
                       "checkpoints": {str(t): v for t, v in res["checkpoints"].items()},
                       "test_curve": res["test_curve"], "val_curve": res["val_curve"],
                       "energy_curve": None}
                append_rec(jl, rec)
                done[key] = rec
            print(f"   {preset} {st:8s} lr={lr:g} wd={wd:g}: {len(missing)} runs,"
                  f" {sec:.0f} s/run", flush=True)

    table_wd(results, out, seeds, presets, best)


def table_wd(results, out, seeds, presets, best):
    jl = os.path.join(results, "runs_r5wd.jsonl")
    reg = {}
    for r in read_jsonl(jl):
        if r["stage"] == "wdmain":
            reg.setdefault((r["preset"], r["strategy"]), {})[r["seed"]] = r
    pub = {}
    for r in read_jsonl(os.path.join(results, "runs.jsonl")):
        if r.get("stage") == "main" and r.get("adapter") == ADAPTER and r["strategy"] in BASE:
            pub.setdefault((r["preset"], r["strategy"]), {})[r["seed"]] = r

    rows = []
    for preset in presets:
        ok = all(len(reg.get((preset, st), {})) >= len(seeds) for st in BASE)
        if not ok:
            print(f"\nPreset {preset}: weight-decay runs incomplete, no table")
            continue
        print(f"\nPreset {preset}: test accuracy (%) at the validation-selected round")
        print(f"   {'strategy':10s}{'published':>11s}{'with wd':>10s}{'wd':>8s}"
              f"{'round pub':>11s}{'round wd':>10s}")
        V, Vp = {}, {}
        for st in BASE:
            v = np.array([selected_acc(reg[(preset, st)][s])[0] for s in seeds])
            t = np.array([selected_acc(reg[(preset, st)][s])[1] for s in seeds])
            vp = np.array([selected_acc(pub[(preset, st)][s])[0] for s in seeds])
            tp = np.array([selected_acc(pub[(preset, st)][s])[1] for s in seeds])
            V[st], Vp[st] = v, vp
            wd = best[(preset, st)][2]
            print(f"   {st:10s}{vp.mean():11.2f}{v.mean():10.2f}{wd:8g}"
                  f"{tp.mean():11.0f}{t.mean():10.0f}")
            rows.append({"preset": preset, "strategy": st, "wd": wd,
                         "acc_published": float(vp.mean()), "acc_wd": float(v.mean()),
                         "sd_wd": float(v.std(ddof=1)),
                         "round_published": float(tp.mean()), "round_wd": float(t.mean())})
        print("   transfer gain over local-only (points), published against regularized:")
        fam = [fa.paired(V[st], V["local"]) for st in ("fedavg", "oracle")]
        famp = [fa.paired(Vp[st], Vp["local"]) for st in ("fedavg", "oracle")]
        for st, a, b, p in zip(("fedavg", "oracle"), famp, fam,
                               fa.holm([f["p_t"] for f in fam])):
            print(f"      {st:8s} published {a['diff']:+.2f}"
                  f" [{a['ci_lo']:+.2f}, {a['ci_hi']:+.2f}]   with wd {b['diff']:+.2f}"
                  f" [{b['ci_lo']:+.2f}, {b['ci_hi']:+.2f}]  Holm p {p:.3f}")
            for r_ in rows:
                if r_["preset"] == preset and r_["strategy"] == st:
                    r_.update(gain_published=a["diff"], gain_wd=b["diff"],
                              gain_wd_lo=b["ci_lo"], gain_wd_hi=b["ci_hi"], p_holm=p)
        # does the fixed-budget reversal survive regularization?
        print("   fixed budgets, local-only against FedAvg (accuracy at the round, not selected):")
        nr = min(len(reg[(preset, st)][seeds[0]]["test_curve"]) for st in BASE)
        for b_ in (min(40, nr), min(200, nr)):
            loc = np.array([np.asarray(reg[(preset, "local")][s]["test_curve"], float)[b_ - 1] * 100
                            for s in seeds])
            fav = np.array([np.asarray(reg[(preset, "fedavg")][s]["test_curve"], float)[b_ - 1] * 100
                            for s in seeds])
            d = fa.paired(fav, loc)
            print(f"      round {b_:3d}: local {loc.mean():6.2f}  FedAvg {fav.mean():6.2f}"
                  f"   FedAvg - local {d['diff']:+.2f} [{d['ci_lo']:+.2f}, {d['ci_hi']:+.2f}]")
            rows.append({"preset": preset, "strategy": f"fedavg_minus_local_r{b_}",
                         "wd": best[(preset, "fedavg")][2], "acc_published": "",
                         "acc_wd": float(fav.mean()), "sd_wd": float(fav.std(ddof=1)),
                         "round_published": "", "round_wd": b_,
                         "gain_wd": d["diff"], "gain_wd_lo": d["ci_lo"], "gain_wd_hi": d["ci_hi"]})
    if rows:
        fn = os.path.join(out, "T_r5_weightdecay.csv")
        keys = sorted({k for r in rows for k in r})
        with open(fn, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=keys, restval="")
            w.writeheader(); w.writerows(rows)
        print(f"\nwritten: {fn}")


# ------------------------------------------------------------------ part: federation sweep
def _meta_names(meta, nspec, C):
    for k, v in meta.items():
        if isinstance(v, list) and len(v) == nspec and all(isinstance(e, str) for e in v):
            return k, v
    for k, v in meta.items():
        if isinstance(v, list) and len(v) == C and all(isinstance(e, str) for e in v):
            return k, v
    return None, None


def collect_specialties(feats, presets=("A", "B")):
    """name -> (list of three client dicts, n_classes of those clients)."""
    pool, order = {}, []
    for p in presets:
        z = np.load(os.path.join(feats, f"preset_{p}.npz"), allow_pickle=False)
        meta = json.loads(str(z["meta"]))
        spec = np.array(meta["client_specialty"])
        C = int(meta["n_clients"])
        nspec = len(np.unique(spec))
        _, names = _meta_names(meta, nspec, C)
        if names is None:
            raise SystemExit("no specialty names in the preset metadata")
        for s in range(nspec):
            cl = np.where(spec == s)[0]
            nm = names[s] if len(names) == nspec else names[int(cl[0])]
            pool[nm] = ([{k: z[f"{k}_{c}"] for k in ("Xtr", "ytr", "Xva", "yva", "Xte", "yte")}
                         for c in cl],
                        [meta["n_classes"][int(c)] for c in cl])
            order.append(nm)
    return pool, order


def build_federation(pool, names, path):
    arrays, ncls, spec = {}, [], []
    c = 0
    for s, nm in enumerate(names):
        clients, kcl = pool[nm]
        for cl, k in zip(clients, kcl):
            for key, v in cl.items():
                arrays[f"{key}_{c}"] = v
            ncls.append(int(k)); spec.append(s); c += 1
    meta = {"n_clients": c, "n_classes": ncls, "client_specialty": spec,
            "specialties": list(names)}
    arrays["meta"] = np.array(json.dumps(meta))
    np.savez_compressed(path, **arrays)
    return meta


def sweep_federations(order, n=SWEEP_N, seed=7):
    """n five-specialty federations drawn at random from the ten cached subsets, excluding the
    two used in the paper."""
    paper = [tuple(sorted(order[:5])), tuple(sorted(order[5:]))]
    allc = [c for c in itertools.combinations(sorted(order), 5) if list(c) not in paper]
    rng = np.random.default_rng(seed)
    pick = rng.choice(len(allc), size=n, replace=False)
    return [list(allc[i]) for i in sorted(pick)]


def part_sweep(feats, results, out, presets_unused):
    jl = os.path.join(results, "runs_r5sweep.jsonl")
    done = {r["key"] for r in read_jsonl(jl)}
    pool, order = collect_specialties(feats)
    print(f"\ncomment 7: ten cached subsets: {order}")
    feds = sweep_federations(order)
    seeds = list(fb.MAIN_SEEDS[:SWEEP_SEEDS])
    meta_path = os.path.join(out, "r5_sweep_federations.json")
    json.dump({f"F{i+1}": f for i, f in enumerate(feds)}, open(meta_path, "w"), indent=1)
    print(f"   {len(feds)} federations drawn; written {meta_path}")
    for i, f in enumerate(feds):
        print(f"      F{i+1}: {', '.join(f)}")

    for i, names in enumerate(feds):
        tag = f"F{i+1}"
        path = os.path.join(feats, f"preset_{tag}.npz")
        if not os.path.exists(path):
            build_federation(pool, names, path)
        meta, sp = fb.load_preset(path)
        for st in BASE:
            # tune the learning rate on one seed
            scores = {}
            for lr in SWEEP_LRS:
                key = f"swtune|{tag}|{ADAPTER}|{st}|{fb.TUNE_SEED}|{lr:g}|0"
                hit = [r for r in read_jsonl(jl) if r["key"] == key]
                if hit:
                    scores[lr] = hit[0]["val_score"]
                    continue
                t0 = time.time()
                outs = fb.run_batch(meta, sp, ADAPTER, st, [(fb.TUNE_SEED, lr, 0.0)],
                                    rounds=fb.TUNE_ROUNDS, checkpoints=fb.TUNE_CHECKPOINTS,
                                    keep=False)[0]
                score = float(np.mean([outs[0]["checkpoints"][t]["val_acc_eq"]
                                       for t in fb.TUNE_CHECKPOINTS]))
                scores[lr] = score
                append_rec(jl, {"key": key, "stage": "swtune", "preset": tag, "adapter": ADAPTER,
                                "strategy": st, "seed": fb.TUNE_SEED, "lr": lr, "mu": 0.0,
                                "val_score": score, "sec": time.time() - t0,
                                "test_curve": outs[0]["test_curve"],
                                "val_curve": outs[0]["val_curve"],
                                "checkpoints": {str(t): v for t, v in outs[0]["checkpoints"].items()},
                                "energy_curve": None})
                done.add(key)
            lr = max(scores, key=scores.get)
            missing = [s for s in seeds
                       if f"swmain|{tag}|{ADAPTER}|{st}|{s}|{lr:g}|0" not in done]
            if not missing:
                continue
            t0 = time.time()
            outs = fb.run_batch(meta, sp, ADAPTER, st, [(s, lr, 0.0) for s in missing],
                                rounds=fb.ROUNDS, checkpoints=fb.CHECKPOINTS, keep=False)[0]
            sec = (time.time() - t0) / len(missing)
            for s, res in zip(missing, outs):
                key = f"swmain|{tag}|{ADAPTER}|{st}|{s}|{lr:g}|0"
                append_rec(jl, {"key": key, "stage": "swmain", "preset": tag, "adapter": ADAPTER,
                                "strategy": st, "seed": s, "lr": lr, "mu": 0.0, "sec": sec,
                                "checkpoints": {str(t): v for t, v in res["checkpoints"].items()},
                                "test_curve": res["test_curve"], "val_curve": res["val_curve"],
                                "energy_curve": None})
                done.add(key)
            print(f"   {tag} {st:8s} lr={lr:g}: {len(missing)} runs, {sec:.0f} s/run", flush=True)
    table_sweep(results, out, feds, seeds)


def table_sweep(results, out, feds, seeds):
    by = {}
    for r in read_jsonl(os.path.join(results, "runs_r5sweep.jsonl")):
        if r["stage"] == "swmain":
            by.setdefault((r["preset"], r["strategy"]), {})[r["seed"]] = r
    for r in read_jsonl(os.path.join(results, "runs.jsonl")):
        if r.get("stage") == "main" and r.get("adapter") == ADAPTER and r["strategy"] in BASE:
            by.setdefault((r["preset"], r["strategy"]), {})[r["seed"]] = r

    tags = [f"F{i+1}" for i in range(len(feds))]
    rows = []
    print("\nTransfer gain over local-only (points), validation-selected round")
    print(f"   {'federation':12s}{'FedAvg':>9s}{'95% CI':>18s}{'oracle':>9s}{'95% CI':>18s}")
    for tag, use_seeds in [("A", list(fb.MAIN_SEEDS[:10])), ("B", list(fb.MAIN_SEEDS[:10]))] + \
                          [(t, seeds) for t in tags]:
        have = {st: by.get((tag, st), {}) for st in BASE}
        if any(len(have[st]) < len(use_seeds) for st in BASE):
            print(f"   {tag:12s} incomplete")
            continue
        V = {st: np.array([selected_acc(have[st][s])[0] for s in use_seeds]) for st in BASE}
        res = {st: fa.paired(V[st], V["local"]) for st in ("fedavg", "oracle")}
        print(f"   {tag:12s}{res['fedavg']['diff']:+9.2f}"
              f"   [{res['fedavg']['ci_lo']:+.2f}, {res['fedavg']['ci_hi']:+.2f}]"
              f"{res['oracle']['diff']:+9.2f}"
              f"   [{res['oracle']['ci_lo']:+.2f}, {res['oracle']['ci_hi']:+.2f}]")
        names = (feds[tags.index(tag)] if tag in tags else
                 ["(paper preset " + tag + ")"])
        rows.append({"federation": tag, "specialties": "; ".join(names),
                     "n_seeds": len(use_seeds),
                     "local": float(V["local"].mean()),
                     "fedavg": float(V["fedavg"].mean()), "oracle": float(V["oracle"].mean()),
                     "gain_fedavg": res["fedavg"]["diff"],
                     "fedavg_lo": res["fedavg"]["ci_lo"], "fedavg_hi": res["fedavg"]["ci_hi"],
                     "gain_oracle": res["oracle"]["diff"],
                     "oracle_lo": res["oracle"]["ci_lo"], "oracle_hi": res["oracle"]["ci_hi"],
                     "has_organ_pair": int("OrganAMNIST" in names and "OrganCMNIST" in names)})
    if rows:
        g = np.array([r["gain_fedavg"] for r in rows])
        neg = int(np.sum(g < 0))
        print(f"\n   FedAvg transfer gain across {len(rows)} federations:"
              f" {g.min():+.2f} to {g.max():+.2f} points, negative in {neg} of {len(rows)}")
        o = np.array([r["gain_oracle"] for r in rows])
        print(f"   specialty oracle: {o.min():+.2f} to {o.max():+.2f} points,"
              f" negative in {int(np.sum(o < 0))} of {len(rows)}")
        fn = os.path.join(out, "T_r5_sweep.csv")
        with open(fn, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
        print(f"\nwritten: {fn}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["wd", "sweep"], required=True)
    ap.add_argument("--feats", default="feats")
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default="analysis")
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--presets", default="A,B")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    seeds = list(fb.MAIN_SEEDS[:args.seeds])
    presets = args.presets.split(",")
    if args.part == "wd":
        part_wd(args.feats, args.results, args.out, seeds, presets)
    else:
        part_sweep(args.feats, args.results, args.out, presets)
    print(f"\nfedbench_r5b --part {args.part} complete", flush=True)


if __name__ == "__main__":
    main()

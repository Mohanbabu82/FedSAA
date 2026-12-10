#!/usr/bin/env python3
"""Revision experiments for Reviewer 5, part A.

Four controls, all on the cached features (no feature extraction, no GPU):

  comment 5  oracle_rand  The specialty oracle averages over the three clients of a specialty.
                          Those three clients are IID splits of one dataset, so the oracle may be
                          buying three times the data rather than exploiting specialty structure.
                          Control: the same aggregation over random groups of three clients drawn
                          from three DIFFERENT specialties. Same group size, no specialty structure.

  comment 4  ifca         IFCA (Ghosh et al., 2020) is reviewed in Section II but never run.
                          K cluster adapters; each round every client adopts the cluster adapter
                          with the lowest loss on its own training data, trains it, and the server
                          averages within the clusters so formed. K = 5, the number of specialties,
                          which is the most favourable choice. We also report how well the
                          discovered clusters recover the specialties (adjusted Rand index).

  comment 6  preset Bx    OrganAMNIST and OrganCMNIST are axial and coronal views of the same LiTS
                          CT volumes, so Preset B counts one specialty twice. Preset Bx drops the
                          three OrganCMNIST clients and reruns local-only, FedAvg and the oracle.

  comment 8  smoothed     Validation sets are small (27 images for a BreastMNIST client), so the
                          validation-selected round is noisy (SD 41 rounds in Preset B). Reselect
                          every run with a smoothed validation curve and check the conclusions.
                          Pure reanalysis of the saved curves; no training.

Run from the directory holding fedbench_train.py, fedbench_analyze.py, feats/ and results/:

    python fedbench_r5a.py --feats feats --results results --out analysis

Resumable: new records are appended to results/runs_r5a.jsonl and runs.jsonl is never modified.
"""
import argparse
import csv
import json
import os
import time

import numpy as np

import fedbench_train as fb
import fedbench_analyze as fa

ADAPTER = "linear"
BASE = ["local", "fedavg", "oracle"]
SUB = 512          # training images per client used for the IFCA cluster choice
IFCA_K = 5


# ------------------------------------------------------------------ primary metric
def selected_acc(rec, curve="val_curve"):
    """Test accuracy (%) at the round of highest client-averaged validation accuracy, ties to the
    earliest round. Identical to the paper's primary metric."""
    val = np.asarray(rec[curve], float)
    t = int(np.argmax(val))
    return float(rec["test_curve"][t]) * 100.0, t + 1


def read_jsonl(path):
    if not os.path.exists(path):
        return []
    with open(path) as fh:
        return [json.loads(l) for l in fh if l.strip()]


def write_rec(path, stage, preset, strategy, seed, lr, res, sec, extra=None):
    rec = {"key": fb.key_of(stage, preset, ADAPTER, strategy, seed, lr, 0.0),
           "stage": stage, "preset": preset, "adapter": ADAPTER, "strategy": strategy,
           "seed": seed, "lr": lr, "mu": 0.0, "rounds": fb.ROUNDS, "sec": sec,
           "checkpoints": {str(t): v for t, v in res["checkpoints"].items()},
           "test_curve": res["test_curve"], "val_curve": res["val_curve"],
           "energy_curve": None}
    if extra:
        rec.update(extra)
    with open(path, "a") as fh:
        fh.write(json.dumps(rec) + "\n")


# ------------------------------------------------------------------ aggregation patches
_orig_aggregate = fb.aggregate
RAND_GROUPS = None     # set per run before run_batch
IFCA_CTX = None


def _aggregate(strategy, P, n, spec, logs):
    """oracle_rand reuses the oracle's server step with a specialty-blind grouping; ifca replaces it."""
    if strategy == "oracle_rand":
        return _orig_aggregate("oracle", P, n, RAND_GROUPS, logs)
    if strategy == "ifca":
        return _ifca_step(P, n, logs)
    return _orig_aggregate(strategy, P, n, spec, logs)


fb.aggregate = _aggregate


def random_groups(spec, rng, tries=20000):
    """A partition into groups of three, each group holding three different specialties."""
    spec = np.asarray(spec)
    C = len(spec)
    k = C // 3
    assert C % 3 == 0, "random grouping assumes groups of three"
    for _ in range(tries):
        perm = rng.permutation(C)
        g = np.empty(C, int)
        for i, c in enumerate(perm):
            g[c] = i % k
        if all(len(set(spec[g == j].tolist())) == 3 for j in range(k)):
            return g
    raise RuntimeError("no specialty-disjoint grouping found")


def _client_loss(Pk):
    """Mean training cross-entropy per (replica, client) under one candidate adapter."""
    ctx = IFCA_CTX
    logits, _ = fb.forward(Pk, ctx["X"], ctx["kmask"], ADAPTER)   # (R, C, m, K)
    sh = logits - logits.max(-1, keepdims=True)
    lse = np.log(np.exp(sh).sum(-1))
    y = np.broadcast_to(ctx["y"], logits.shape[:-1])
    ll = np.take_along_axis(sh, y[..., None], -1)[..., 0] - lse
    return -(ll * ctx["wrow"][None]).sum(-1)                      # (R, C)


def _ifca_step(P, n, logs):
    """One IFCA server step: form K cluster adapters from the current assignment, then let every
    client re-choose the cluster whose adapter gives it the lowest local training loss."""
    ctx = IFCA_CTX
    R, C = P["A"].shape[:2]
    K = ctx["K"]
    assign = ctx["assign"]
    w = n.astype(np.float64)
    Ak = np.zeros((R, K) + P["A"].shape[2:], np.float32)
    Bk = np.zeros((R, K) + P["B"].shape[2:], np.float32)
    for r in range(R):
        for k in range(K):
            idx = assign[r] == k
            if not idx.any():                      # empty cluster keeps one client's adapter
                idx = np.zeros(C, bool)
                idx[ctx["rng"].integers(C)] = True
            ww = (w[idx] / w[idx].sum()).astype(np.float32)
            Ak[r, k] = np.tensordot(ww, P["A"][r, idx], axes=([0], [0]))
            Bk[r, k] = np.tensordot(ww, P["B"][r, idx], axes=([0], [0]))
    loss = np.empty((R, C, K), np.float64)
    for k in range(K):
        Pk = {"W": P["W"], "c": P["c"],
              "A": np.repeat(Ak[:, k][:, None], C, 1),
              "B": np.repeat(Bk[:, k][:, None], C, 1)}
        loss[:, :, k] = _client_loss(Pk)
    new = loss.argmin(-1)
    for r in range(R):
        for c in range(C):
            P["A"][r, c] = Ak[r, new[r, c]]
            P["B"][r, c] = Bk[r, new[r, c]]
    ctx["assign"] = new
    for r in range(R):
        logs[r]["assign"] = new[r].tolist()


def ifca_setup(meta, sp, seed, K=IFCA_K):
    """Fix the training subsample used for the cluster choice and the random initial assignment."""
    global IFCA_CTX
    tr = sp["tr"]
    rng = np.random.default_rng(10_000 + seed)
    m = int(min(SUB, tr.n.max()))
    idx = np.zeros((tr.C, m), np.int64)
    wrow = np.zeros((tr.C, m), np.float32)
    for c in range(tr.C):
        take = int(min(m, tr.n[c]))
        idx[c, :take] = rng.choice(tr.n[c], size=take, replace=False)
        wrow[c, :take] = 1.0 / take
    rows = np.arange(tr.C)[:, None]
    nclass = np.array(meta["n_classes"])
    assign = np.array([[i % K for i in rng.permutation(tr.C)] for _ in range(1)])
    perm = rng.permutation(tr.C)
    a = np.empty(tr.C, int)
    for i, c in enumerate(perm):
        a[c] = i % K
    assign = a[None, :]
    IFCA_CTX = {"X": tr.X[rows, idx], "y": tr.y[rows, idx], "wrow": wrow,
                "kmask": np.arange(int(nclass.max()))[None, :] < nclass[:, None],
                "K": K, "assign": assign, "rng": rng}


def adjusted_rand(a, b):
    a, b = np.asarray(a), np.asarray(b)
    n = len(a)
    ua, ub = np.unique(a), np.unique(b)
    cont = np.zeros((len(ua), len(ub)), np.int64)
    for i, x in enumerate(ua):
        for j, y in enumerate(ub):
            cont[i, j] = np.sum((a == x) & (b == y))
    def c2(v):
        v = np.asarray(v, np.float64)
        return (v * (v - 1) / 2).sum()
    sij, sa, sb = c2(cont), c2(cont.sum(1)), c2(cont.sum(0))
    exp = sa * sb / c2([n])
    mx = (sa + sb) / 2
    return float((sij - exp) / (mx - exp)) if mx != exp else 1.0


# ------------------------------------------------------------------ comment 5 and 4: new strategies
def run_new_strategies(feats, results, out, seeds, presets):
    """oracle_rand and ifca, both presets, one replica per batch so each seed gets its own
    grouping / cluster initialization."""
    global RAND_GROUPS
    jl = os.path.join(results, "runs_r5a.jsonl")
    sel = json.load(open(os.path.join(results, "selected_configs.json")))
    have = {}
    for r in read_jsonl(jl):
        have.setdefault((r["preset"], r["strategy"]), {})[r["seed"]] = r

    todo = [(p, st, s) for p in presets for st in ("oracle_rand", "ifca") for s in seeds
            if s not in have.get((p, st), {})]
    print(f"\ncomment 5 and 4: {len(todo)} runs to do (oracle_rand, ifca)", flush=True)
    data = {p: fb.load_preset(os.path.join(feats, f"preset_{p}.npz")) for p in presets}
    for preset, st, seed in todo:
        meta, sp = data[preset]
        # oracle_rand uses the oracle's tuned rate; ifca is a clustering rule, so it uses it too
        lr = float(sel[f"{preset}|{ADAPTER}|oracle"]["lr"])
        spec = np.array(meta["client_specialty"])
        extra = {}
        if st == "oracle_rand":
            RAND_GROUPS = random_groups(spec, np.random.default_rng(20_000 + seed))
            extra["groups"] = RAND_GROUPS.tolist()
        else:
            ifca_setup(meta, sp, seed)
            extra["ifca_K"] = IFCA_K
        t0 = time.time()
        outs, _ = fb.run_batch(meta, sp, ADAPTER, st, [(seed, lr, 0.0)],
                               rounds=fb.ROUNDS, checkpoints=fb.CHECKPOINTS, keep=False)
        sec = time.time() - t0
        if st == "ifca":
            assign = IFCA_CTX["assign"][0].tolist()
            extra["assign_final"] = assign
            extra["ari"] = adjusted_rand(assign, spec)
        write_rec(jl, "r5a", preset, st, seed, lr, outs[0], sec, extra)
        print(f"   {preset} {st} seed {seed}: {sec:.0f}s"
              + (f", ARI {extra['ari']:+.3f}" if st == "ifca" else ""), flush=True)


def table_new_strategies(results, out, seeds, presets):
    jl = os.path.join(results, "runs_r5a.jsonl")
    base = {}
    for r in read_jsonl(os.path.join(results, "runs.jsonl")):
        if r.get("stage") == "main" and r.get("adapter") == ADAPTER and r["strategy"] in BASE:
            base.setdefault((r["preset"], r["strategy"]), {})[r["seed"]] = r
    new = {}
    for r in read_jsonl(jl):
        new.setdefault((r["preset"], r["strategy"]), {})[r["seed"]] = r

    rows = []
    print("\nTest accuracy (%) at the validation-selected round, 10 seeds")
    for preset in presets:
        pool = {}
        for st in BASE:
            h = base.get((preset, st), {})
            if len(h) >= len(seeds):
                pool[st] = np.array([selected_acc(h[s])[0] for s in seeds])
        for st in ("oracle_rand", "ifca"):
            h = new.get((preset, st), {})
            if len(h) >= len(seeds):
                pool[st] = np.array([selected_acc(h[s])[0] for s in seeds])
        if "local" not in pool:
            continue
        print(f"\nPreset {preset}")
        for st, v in pool.items():
            print(f"   {st:12s} {v.mean():6.2f} +/- {v.std(ddof=1):.2f}")
        names = [st for st in ("fedavg", "oracle", "oracle_rand", "ifca") if st in pool]
        fam = [fa.paired(pool[st], pool["local"]) for st in names]
        padj = fa.holm([f["p_t"] for f in fam])
        print("   transfer gain over local-only (points):")
        for st, res, p in zip(names, fam, padj):
            print(f"      {st:12s} {res['diff']:+.2f} [{res['ci_lo']:+.2f}, {res['ci_hi']:+.2f}]"
                  f"  Holm p {p:.3f}  same sign {res['same_sign']}/{res['n']}")
            rows.append({"preset": preset, "strategy": st, "contrast": "vs local",
                         "mean": float(pool[st].mean()), "sd": float(pool[st].std(ddof=1)),
                         "diff": res["diff"], "ci_lo": res["ci_lo"], "ci_hi": res["ci_hi"],
                         "p_holm": p, "same_sign": res["same_sign"], "n": res["n"]})
        if "oracle" in pool and "oracle_rand" in pool:
            res = fa.paired(pool["oracle"], pool["oracle_rand"])
            print(f"   specialty structure, over and above group size:"
                  f" oracle - random grouping {res['diff']:+.2f}"
                  f" [{res['ci_lo']:+.2f}, {res['ci_hi']:+.2f}] p {res['p_t']:.3f}"
                  f"  same sign {res['same_sign']}/{res['n']}")
            rows.append({"preset": preset, "strategy": "oracle", "contrast": "vs oracle_rand",
                         "mean": float(pool["oracle"].mean()), "sd": float(pool["oracle"].std(ddof=1)),
                         "diff": res["diff"], "ci_lo": res["ci_lo"], "ci_hi": res["ci_hi"],
                         "p_holm": res["p_t"], "same_sign": res["same_sign"], "n": res["n"]})
        ar = [r_["ari"] for r_ in new.get((preset, "ifca"), {}).values() if "ari" in r_]
        if ar:
            print(f"   IFCA cluster recovery of the specialties: ARI {np.mean(ar):+.3f}"
                  f" +/- {np.std(ar, ddof=1):.3f} over {len(ar)} seeds")
            rows.append({"preset": preset, "strategy": "ifca", "contrast": "ARI vs specialty",
                         "mean": float(np.mean(ar)), "sd": float(np.std(ar, ddof=1)),
                         "diff": "", "ci_lo": "", "ci_hi": "", "p_holm": "",
                         "same_sign": "", "n": len(ar)})
    if rows:
        fn = os.path.join(out, "T_r5_grouping.csv")
        with open(fn, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
        print(f"\nwritten: {fn}")


# ------------------------------------------------------------------ comment 6: drop OrganCMNIST
def _meta_names(meta, nspec, C):
    """Find the list of specialty names in the preset metadata, whatever it is called."""
    for k, v in meta.items():
        if isinstance(v, list) and len(v) == nspec and all(isinstance(e, str) for e in v):
            return k, v
    for k, v in meta.items():
        if isinstance(v, list) and len(v) == C and all(isinstance(e, str) for e in v):
            return k, v
    return None, None


def build_dropped_preset(feats, preset, drop_match, out_path):
    """Write a new preset .npz with every client of the matching specialty removed."""
    src = os.path.join(feats, f"preset_{preset}.npz")
    z = np.load(src, allow_pickle=False)
    meta = json.loads(str(z["meta"]))
    spec = np.array(meta["client_specialty"])
    C = int(meta["n_clients"])
    nspec = len(np.unique(spec))
    key, names = _meta_names(meta, nspec, C)
    print(f"   preset {preset}: {C} clients, {nspec} specialties, meta keys {sorted(meta)}")
    if names is None:
        raise SystemExit("could not find specialty names in the preset metadata")
    if len(names) == C:
        per_spec = [names[int(np.where(spec == s)[0][0])] for s in range(nspec)]
    else:
        per_spec = list(names)
    print(f"   specialties: {per_spec}")
    hit = [i for i, nm in enumerate(per_spec) if drop_match.lower() in nm.lower()]
    if len(hit) != 1:
        raise SystemExit(f"{drop_match!r} matched {len(hit)} specialties in {per_spec}")
    drop = hit[0]
    keep = np.where(spec != drop)[0]
    print(f"   dropping specialty {drop} ({per_spec[drop]}): clients {np.where(spec == drop)[0].tolist()}")

    arrays = {}
    for new_c, old_c in enumerate(keep):
        for s in ("tr", "va", "te"):
            arrays[f"X{s}_{new_c}"] = z[f"X{s}_{old_c}"]
            arrays[f"y{s}_{new_c}"] = z[f"y{s}_{old_c}"]
    old_spec = spec[keep]
    remap = {old: new for new, old in enumerate(sorted(set(old_spec.tolist())))}
    newmeta = dict(meta)
    newmeta["n_clients"] = int(len(keep))
    newmeta["n_classes"] = [meta["n_classes"][c] for c in keep]
    newmeta["client_specialty"] = [remap[int(s)] for s in old_spec]
    if key is not None:
        newmeta[key] = ([per_spec[s] for s in sorted(remap)] if len(names) == nspec
                        else [names[c] for c in keep])
    newmeta["derived_from"] = preset
    newmeta["dropped_specialty"] = per_spec[drop]
    arrays["meta"] = np.array(json.dumps(newmeta))
    np.savez_compressed(out_path, **arrays)
    print(f"   written {out_path}: {len(keep)} clients, {len(remap)} specialties")
    return newmeta


def run_dropped(feats, results, out, seeds, preset="B", drop="OrganC", tag="Bx"):
    jl = os.path.join(results, "runs_r5a.jsonl")
    path = os.path.join(feats, f"preset_{tag}.npz")
    print(f"\ncomment 6: Preset {tag} = Preset {preset} without {drop}")
    if not os.path.exists(path):
        build_dropped_preset(feats, preset, drop, path)
    sel = json.load(open(os.path.join(results, "selected_configs.json")))
    have = {}
    for r in read_jsonl(jl):
        if r["preset"] == tag:
            have.setdefault(r["strategy"], {})[r["seed"]] = r
    todo = [(st, [s for s in seeds if s not in have.get(st, {})]) for st in BASE]
    todo = [(st, m) for st, m in todo if m]
    print(f"   {sum(len(m) for _, m in todo)} runs to do", flush=True)
    if todo:
        meta, sp = fb.load_preset(path)
        for st, missing in todo:
            lr = float(sel[f"{preset}|{ADAPTER}|{st}"]["lr"])
            t0 = time.time()
            outs, _ = fb.run_batch(meta, sp, ADAPTER, st, [(s, lr, 0.0) for s in missing],
                                   rounds=fb.ROUNDS, checkpoints=fb.CHECKPOINTS, keep=False)
            sec = (time.time() - t0) / len(missing)
            for s, res in zip(missing, outs):
                write_rec(jl, "r5a", tag, st, s, lr, res, sec)
            print(f"   {st}: {len(missing)} runs, lr={lr:g}, {sec:.0f} s/run", flush=True)
        have = {}
        for r in read_jsonl(jl):
            if r["preset"] == tag:
                have.setdefault(r["strategy"], {})[r["seed"]] = r

    if any(len(have.get(st, {})) < len(seeds) for st in BASE):
        print("   incomplete, no table")
        return
    vals = {st: np.array([selected_acc(have[st][s])[0] for s in seeds]) for st in BASE}
    print(f"\n   Preset {tag}, test accuracy (%) at the validation-selected round:")
    for st in BASE:
        print(f"      {st:10s} {vals[st].mean():6.2f} +/- {vals[st].std(ddof=1):.2f}")
    published = {"fedavg": +2.16, "oracle": +1.82}
    rows = []
    fam = [fa.paired(vals[st], vals["local"]) for st in ("fedavg", "oracle")]
    print("   transfer gain over local-only (points), with the published Preset B value:")
    for st, res, p in zip(("fedavg", "oracle"), fam, fa.holm([f["p_t"] for f in fam])):
        print(f"      {st:8s} {res['diff']:+.2f} [{res['ci_lo']:+.2f}, {res['ci_hi']:+.2f}]"
              f"  Holm p {p:.3f}  same sign {res['same_sign']}/{res['n']}"
              f"   |  full Preset B {published[st]:+.2f}")
        rows.append({"preset": tag, "strategy": st, "mean": float(vals[st].mean()),
                     "sd": float(vals[st].std(ddof=1)), "diff": res["diff"],
                     "ci_lo": res["ci_lo"], "ci_hi": res["ci_hi"], "p_holm": p,
                     "same_sign": res["same_sign"], "n": res["n"],
                     "published_full_B": published[st]})
    fn = os.path.join(out, "T_r5_dropOrganC.csv")
    with open(fn, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print(f"\n   written: {fn}")


# ------------------------------------------------------------------ comment 8: selection noise
def smooth(v, w):
    """Centred moving average of width w, shortened at the ends."""
    v = np.asarray(v, float)
    k = w // 2
    out = np.empty_like(v)
    for i in range(len(v)):
        out[i] = v[max(0, i - k):i + k + 1].mean()
    return out


def selection_noise(results, out, seeds, window=11):
    """Reselect every run with a smoothed validation curve and compare with the raw selection."""
    by = {}
    for r in read_jsonl(os.path.join(results, "runs.jsonl")):
        if r.get("stage") == "main" and r.get("adapter") == ADAPTER:
            by.setdefault((r["preset"], r["strategy"]), {})[r["seed"]] = r
    rows = []
    print(f"\ncomment 8: validation-selected round, raw against a width-{window} moving average")
    for preset in ("A", "B"):
        print(f"\nPreset {preset}")
        print(f"   {'strategy':14s}{'acc raw':>9s}{'acc smooth':>12s}{'round raw':>11s}"
              f"{'sd':>6s}{'round sm':>10s}{'sd':>6s}")
        for (p_, st), have in sorted(by.items()):
            if p_ != preset or len(have) < len(seeds):
                continue
            a_raw, a_sm, t_raw, t_sm = [], [], [], []
            for s in seeds:
                rec = have[s]
                test = np.asarray(rec["test_curve"], float)
                val = np.asarray(rec["val_curve"], float)
                i = int(np.argmax(val))
                j = int(np.argmax(smooth(val, window)))
                a_raw.append(test[i] * 100); t_raw.append(i + 1)
                a_sm.append(test[j] * 100); t_sm.append(j + 1)
            print(f"   {st:14s}{np.mean(a_raw):9.2f}{np.mean(a_sm):12.2f}"
                  f"{np.mean(t_raw):11.0f}{np.std(t_raw, ddof=1):6.0f}"
                  f"{np.mean(t_sm):10.0f}{np.std(t_sm, ddof=1):6.0f}")
            rows.append({"preset": preset, "strategy": st,
                         "acc_raw": float(np.mean(a_raw)), "acc_smooth": float(np.mean(a_sm)),
                         "acc_sd_raw": float(np.std(a_raw, ddof=1)),
                         "acc_sd_smooth": float(np.std(a_sm, ddof=1)),
                         "round_raw": float(np.mean(t_raw)), "round_sd_raw": float(np.std(t_raw, ddof=1)),
                         "round_smooth": float(np.mean(t_sm)), "round_sd_smooth": float(np.std(t_sm, ddof=1))})
        pool = {}
        for (p_, st), have in by.items():
            if p_ == preset and len(have) >= len(seeds):
                pool[st] = (np.array([selected_acc(have[s])[0] for s in seeds]),
                            np.array([float(np.asarray(have[s]["test_curve"], float)[
                                int(np.argmax(smooth(have[s]["val_curve"], window)))] * 100)
                                for s in seeds]))
        if "local" in pool and "fedavg" in pool:
            for lab, k in (("raw", 0), ("smoothed", 1)):
                r1 = fa.paired(pool["fedavg"][k], pool["local"][k])
                r2 = (fa.paired(pool["oracle"][k], pool["local"][k]) if "oracle" in pool else None)
                msg = (f"   {lab:9s} FedAvg - local {r1['diff']:+.2f}"
                       f" [{r1['ci_lo']:+.2f}, {r1['ci_hi']:+.2f}]")
                if r2:
                    msg += f"   oracle - local {r2['diff']:+.2f} [{r2['ci_lo']:+.2f}, {r2['ci_hi']:+.2f}]"
                print(msg)
    if rows:
        fn = os.path.join(out, "T_r5_selection_noise.csv")
        with open(fn, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
        print(f"\nwritten: {fn}")


# ------------------------------------------------------------------ self-check
PUBLISHED = {("A", "local"): 72.70, ("A", "fedavg"): 71.84, ("A", "oracle"): 74.67,
             ("B", "local"): 78.11, ("B", "fedavg"): 80.27, ("B", "oracle"): 79.93}


def self_check(results, seeds):
    by = {}
    for r in read_jsonl(os.path.join(results, "runs.jsonl")):
        if r.get("stage") == "main" and r.get("adapter") == ADAPTER and r["strategy"] in BASE:
            by.setdefault((r["preset"], r["strategy"]), {})[r["seed"]] = r
    bad = 0
    print("Self-check: recompute the published validation-selected means from the saved curves")
    for k, pub in PUBLISHED.items():
        have = by.get(k, {})
        if len(have) < len(seeds):
            print(f"   {k[0]} {k[1]:8s} incomplete ({len(have)}/{len(seeds)})"); bad += 1; continue
        v = np.mean([selected_acc(have[s])[0] for s in seeds])
        ok = abs(v - pub) < 0.05
        bad += 0 if ok else 1
        print(f"   {k[0]} {k[1]:8s} recomputed {v:6.2f}  published {pub:6.2f}  {'ok' if ok else 'MISMATCH'}")
    return bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--feats", default="feats")
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default="analysis")
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--presets", default="A,B")
    ap.add_argument("--only", default="", help="comma list of: new,drop,noise")
    ap.add_argument("--check-only", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    seeds = list(fb.MAIN_SEEDS[:args.seeds])
    presets = args.presets.split(",")
    only = set(args.only.split(",")) if args.only else {"new", "drop", "noise"}

    if self_check(args.results, seeds) and not args.check_only:
        print("\n*** self-check failed: the metric here differs from the paper's. Stopping.")
        raise SystemExit(1)
    if args.check_only:
        return
    if "noise" in only:
        selection_noise(args.results, args.out, seeds)
    if "new" in only:
        run_new_strategies(args.feats, args.results, args.out, seeds, presets)
        table_new_strategies(args.results, args.out, seeds, presets)
    if "drop" in only:
        run_dropped(args.feats, args.results, args.out, seeds)
    print("\nfedbench_r5a complete", flush=True)


if __name__ == "__main__":
    main()

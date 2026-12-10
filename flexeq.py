"""Reviewer 4, comment 2 (second part): FlexLoRA in Preset B with equal client weights.

The implemented FlexLoRA baseline weights clients by sample size, while FedSAA-U weights them
equally. In Preset A the participating clients hold equal numbers of training images so the two
coincide; in Preset B they do not, so the FedSAA-U minus FlexLoRA contrast there confounds the
similarity weighting with the client weighting. This runs FlexLoRA with equal client weights in
Preset B over the same ten seeds, so the two can be separated.

Run from the directory holding fedbench_train.py, fedbench_analyze.py, feats/ and results/.
"""
import json
import os

import numpy as np

import fedbench_train as fb
import fedbench_analyze as fa

ADAPTER = "linear"
SEEDS = list(fb.MAIN_SEEDS[:10])
JL = "results/runs_flexeq.jsonl"

_orig_aggregate = fb.aggregate


def _aggregate(strategy, P, n, spec, logs):
    """FlexLoRA's rule with equal client weights instead of sample-size weights."""
    if strategy == "flexlora_eq":
        return _orig_aggregate("flexlora", P, np.ones_like(n), spec, logs)
    return _orig_aggregate(strategy, P, n, spec, logs)


fb.aggregate = _aggregate


def selected(rec):
    v = np.asarray(rec["val_curve"], float)
    return float(rec["test_curve"][int(np.argmax(v))]) * 100


def load(path, keep):
    out = {}
    if os.path.exists(path):
        with open(path) as fh:
            for line in fh:
                if line.strip():
                    r = json.loads(line)
                    if keep(r):
                        out.setdefault(r["strategy"], {})[r["seed"]] = r
    return out


have = load(JL, lambda r: True).get("flexlora_eq", {})
missing = [s for s in SEEDS if s not in have]
print(f"equal-weight FlexLoRA, Preset B: {len(missing)} runs to do", flush=True)

if missing:
    lr = float(json.load(open("results/selected_configs.json"))[f"B|{ADAPTER}|flexlora"]["lr"])
    meta, sp = fb.load_preset("feats/preset_B.npz")
    reps = [(s, lr, 0.0) for s in missing]
    outs, _ = fb.run_batch(meta, sp, ADAPTER, "flexlora_eq", reps,
                           rounds=fb.ROUNDS, checkpoints=fb.CHECKPOINTS, keep=False)
    with open(JL, "a") as fh:
        for (s, _lr, _mu), res in zip(reps, outs):
            fh.write(json.dumps({
                "key": fb.key_of("flexeq", "B", ADAPTER, "flexlora_eq", s, lr, 0.0),
                "stage": "flexeq", "preset": "B", "adapter": ADAPTER,
                "strategy": "flexlora_eq", "seed": s, "lr": lr, "mu": 0.0,
                "rounds": fb.ROUNDS, "test_curve": res["test_curve"],
                "val_curve": res["val_curve"], "energy_curve": None}) + "\n")
    have = load(JL, lambda r: True).get("flexlora_eq", {})
    print(f"  done, lr={lr:g}", flush=True)

main = load("results/runs.jsonl",
            lambda r: (r.get("stage") == "main" and r.get("preset") == "B"
                       and r.get("adapter") == ADAPTER
                       and r.get("strategy") in ("flexlora", "fedsaa_u")))

if any(len(d) < len(SEEDS) for d in (have, main.get("flexlora", {}), main.get("fedsaa_u", {}))):
    raise SystemExit("incomplete records")

eq = np.array([selected(have[s]) for s in SEEDS])
fx = np.array([selected(main["flexlora"][s]) for s in SEEDS])
fu = np.array([selected(main["fedsaa_u"][s]) for s in SEEDS])

print("\nPreset B, linear adapter, test accuracy (%) at the validation-selected round, 10 seeds")
print(f"  FlexLoRA, sample-size weights  {fx.mean():6.2f} +/- {fx.std(ddof=1):.2f}")
print(f"  FlexLoRA, equal weights        {eq.mean():6.2f} +/- {eq.std(ddof=1):.2f}")
print(f"  FedSAA-U (equal weights)       {fu.mean():6.2f} +/- {fu.std(ddof=1):.2f}")

fam = [fa.paired(fu, fx), fa.paired(fu, eq), fa.paired(eq, fx)]
names = ["FedSAA-U - FlexLoRA(sample-size)",
         "FedSAA-U - FlexLoRA(equal)",
         "FlexLoRA(equal) - FlexLoRA(sample-size)"]
rows = []
for nm, r, p in zip(names, fam, fa.holm([f["p_t"] for f in fam])):
    print(f"  {nm:40s} {r['diff']:+.2f} [{r['ci_lo']:+.2f}, {r['ci_hi']:+.2f}]"
          f"  Holm p {p:.3f}  same sign {r['same_sign']}/{r['n']}")
    rows.append({"contrast": nm, "diff": r["diff"], "ci_lo": r["ci_lo"], "ci_hi": r["ci_hi"],
                 "p_holm": p, "same_sign": r["same_sign"], "n": r["n"]})

import csv
os.makedirs("analysis", exist_ok=True)
with open("analysis/T_flexlora_weighting.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
print("\nwritten: analysis/T_flexlora_weighting.csv")

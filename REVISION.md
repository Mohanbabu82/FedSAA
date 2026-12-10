# Revision experiments (IEEE Access Access-2026-61591)

Five controls and two added baselines were run during revision, in response to reviewer comments.
Each is reproduced by one of the scripts in this repository. All of them reuse the cached features
and the run records of the main experiments; none re-extracts features.

Every script begins by recomputing six published numbers from the saved validation and test curves
and refuses to run if any of them differs by more than 0.05 points, so a change in the metric cannot
pass unnoticed:

```
A local  72.70   A fedavg  71.84   A oracle  74.67
B local  78.11   B fedavg  80.27   B oracle  79.93
```

## `fedbench_lrmatch.py`

Matched-learning-rate retention ablation, the size-matched Preset A rerun, and the within-budget
validation-selected table.

| Result | Finding |
|---|---|
| Retention at matched rates | The sign depends on the learning rate. Preset A at 3e-4: removing retention **+1.15** (CI 0.95 to 1.34); at 3e-3: **-5.72** (CI -6.38 to -5.07). Preset B: nothing significant (max 0.27, Holm p 0.66). |
| Size-matched Preset A | FedAvg -0.85 becomes **-0.24** (CI -0.65 to 0.16, 5/10 seeds), no longer distinguishable from zero. Oracle +1.98 becomes **+3.33** (10/10). |
| Within-budget selection | Appendix Table XV of the manuscript. |

## `flexeq.py`

FlexLoRA in Preset B with equal client weights instead of sample-size weights, 10 seeds.

| Rule | Accuracy |
|---|---|
| FlexLoRA, sample-size weights | 80.09 +/- 0.50 |
| FlexLoRA, equal weights | 79.77 +/- 0.30 |
| FedSAA-U (equal weights) | 79.98 +/- 0.31 |

With the weighting matched, FedSAA-U is **+0.21** above FlexLoRA (CI -0.10 to 0.51, Holm p 0.48)
rather than -0.12 below it. Neither version is distinguishable from zero.

## `fedbench_r5a.py`

Four controls: `--only new,drop,noise`.

| Control | Finding |
|---|---|
| Random grouping (same group size, specialties mixed) | Preset A **-2.01** against the oracle's +1.98; oracle minus random grouping **+3.99** (CI 3.48 to 4.49, 10/10). Preset B +0.92 (0.32 to 1.51, 8/10). The oracle's gain is not a three-times-data effect. |
| IFCA, K = 5 | +1.75 (A) and +1.53 (B) over local-only training, within 0.3 points of the specialty oracle. Cluster recovery of the specialties: adjusted Rand index **0.96** (A) and **0.88** (B). |
| Preset Bx (Preset B without OrganCMNIST) | FedAvg +2.25 against +2.16 in full Preset B; oracle +1.49 against +1.82. |
| Smoothed round selection | No accuracy moves by more than 0.55 points, no comparison changes sign. |

## `fedbench_r5b.py`

Two parts: `--part wd` and `--part sweep`.

**Weight decay**, tuned jointly with the learning rate over {0, 1e-4, 1e-3, 1e-2}, so the published
unregularized setting is inside the search space. Local-only training reaches 72.70% in Preset A
with weight decay against 72.70% without it. The fixed-budget reversal survives: local-only leads
FedAvg by 3.77 points at round 40 and trails by 2.03 at round 200.

**Federation sweep**, eight further five-specialty federations drawn at random from the ten cached
subsets, five seeds each. Transfer gain over local-only training:

| | FedAvg | Specialty oracle |
|---|---|---|
| Preset A | -0.85 (-1.26, -0.44) | +1.98 (+1.78, +2.17) |
| Preset B | +2.16 (+1.49, +2.84) | +1.82 (+1.02, +2.63) |
| F1 | +0.19 (-0.20, +0.58) | +2.37 (+2.14, +2.59) |
| F2 | +1.33 (-0.02, +2.69) | +1.21 (-0.63, +3.05) |
| F3 | +0.88 (-0.45, +2.20) | +1.78 (+1.44, +2.12) |
| F4 | +0.34 (-1.13, +1.80) | +1.33 (-0.26, +2.93) |
| F5 | +0.80 (-0.37, +1.96) | +1.36 (+0.76, +1.96) |
| F6 | +0.75 (+0.40, +1.11) | +1.81 (+0.26, +3.35) |
| F7 | +1.21 (+1.03, +1.38) | +1.24 (+0.34, +2.14)  |
| F8 | +0.43 (-0.03, +0.89) | +1.84 (+1.27, +2.42) |

FedAvg gained in all eight new federations, so negative transfer occurs in one of the ten examined
rather than being a common outcome. The specialty oracle gained in all ten and exceeded FedAvg in
eight.

## Running them

Place these scripts beside `fedbench_train.py` and `fedbench_analyze.py`, with `feats/` and
`results/` from the main run present:

```
python fedbench_lrmatch.py
python flexeq.py
python fedbench_r5a.py
python fedbench_r5b.py --part wd
python fedbench_r5b.py --part sweep
```

All are resumable: completed runs are skipped and new records are appended to separate
`results/runs_*.jsonl` files. `results/runs.jsonl` from the main experiments is never modified.

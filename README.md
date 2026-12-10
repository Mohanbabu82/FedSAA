# FedSAA: Specialty-Aware Adapter Aggregation — a cross-specialty federated LoRA benchmark

Code and results for a benchmark of federated parameter-efficient fine-tuning (LoRA adapters) for
cross-specialty medical image classification on MedMNIST v2. Each client holds data from one medical
specialty, and specialty-aware aggregation (FedSAA) is compared with standard federated baselines.

The paper reports this as an honest benchmark: under our protocol, FedSAA does **not** beat simpler
baselines such as FedProx, FFA-LoRA or local-only training.

## Methods compared
Centralized, Local-only, Specialty oracle, Linear probe, FedAvg, FedProx, FedSA-LoRA, FFA-LoRA,
FlexLoRA, FedSAA, FedSAA (rho = 0), FedSAA-U. During revision, IFCA and a specialty-blind random
grouping control were added.

## What is in this repository now

```
fedbench_lrmatch.py    # matched learning rates, size-matched Preset A, within-budget selection
flexeq.py              # FlexLoRA in Preset B with equal client weights
fedbench_r5a.py        # random-grouping control, IFCA, Preset B without OrganCMNIST, smoothed selection
fedbench_r5b.py        # weight decay (--part wd); eight-federation sweep (--part sweep)
REVISION.md            # what each revision script tests and what it found
```

Each revision script self-checks against six published numbers before it runs anything, and refuses
to continue if the metric does not reproduce.

## Not yet uploaded

The main pipeline and its records are still being prepared for upload:

```
fedbench_features.py   # frozen ResNet-18 feature extraction for the MedMNIST tasks
fedbench_train.py      # federated training (all strategies, presets A/B, linear / non-linear adapters)
fedbench_analyze.py    # tables (analysis/T_*.csv), figures, analysis/summary.md
results/               # runs.jsonl (518 main runs), per-run metrics, selected configs, preset metadata
analysis/              # result tables and summary.md
```

The four scripts above import `fedbench_train` and `fedbench_analyze` and cannot run without them.

## Protocol

Every run lasts 200 rounds. The reported accuracy is test accuracy at the round with the highest
client-averaged validation accuracy, with equal weight over clients; fixed-budget comparisons at
rounds 40, 100 and 200 are reported alongside it. Ten seeds for the main experiments, five for the
revision sweep. The backbone is an ImageNet-pretrained ResNet-18 used as a frozen feature extractor
on 64 x 64 inputs, so accuracy sits between about 72 and 80%.

## Reproducing

The experiments ran on Kaggle, CPU only. Once the main pipeline is present:

```
python fedbench_features.py
python fedbench_train.py --stage tune
python fedbench_train.py --stage main
python fedbench_analyze.py
```

Extracted features (`feats/`) are not stored here because they are large; `fedbench_features.py`
regenerates them.

## Citation

Manuscript under review at IEEE Access (Access-2026-61591). Citation details will be added on
acceptance.

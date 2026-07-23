# MIMIC-III Baseline Grid-Search Protocol

## 1. Objective

This protocol tunes seven medication-recommendation baselines on the shared
MIMIC-III patient split under a limited budget. Hyperparameters are selected
with seed 42 and the validation set only. The selected configuration is then
frozen and rerun with the final five seeds.

The grid stage must not use test Jaccard, test PRAUC, GT Top-|Y|, or test
frequency-group results for model selection.

## 2. Shared Data Contract

All models use the same canonical files under:

```text
data/MIMIC-III/common/
  records_final.pkl
  voc_final.pkl
  ddi_A_final.pkl
  atc3toSMILES.pkl
```

The ordered patient split is fixed as follows:

| Split | Patients | Visits | AvgGT |
|---|---:|---:|---:|
| Train | 4233 | 10489 | 18.933454 |
| Test | 1058 | 2264 | 19.774735 |
| Validation | 1059 | 2279 | 19.668714 |

MoleRec and MedAlign may load model-specific molecular/text assets from their
own data views, but records, vocabulary, DDI adjacency, and ATC-3-to-SMILES
must remain byte-aligned with `common`.

`ehr_adj_final.pkl` is retained only as an upstream compatibility artifact.
COGNet and VITA rebuild their medication co-occurrence graph from the training
patients after the split. Held-out prescriptions must never contribute EHR
graph edges.

VITA's upstream release filters patients with fewer than two visits. The
unified benchmark disables this filtering so that VITA receives the same test
population as every other model. This improves cross-model comparability but
means the unified VITA score is not expected to be numerically identical to
the upstream paper score.

## 3. Parameter Provenance

When a paper omits an implementation detail, the official release default is
used as the search center. Every run saves the resolved configuration and the
exact command. Do not launch a native baseline `run.py` directly because some
native parser defaults differ from the paper configuration.

| Model | Fixed source/protocol |
|---|---|
| SafeDrug | Paper settings; fixed `dim=64`, model dropout `0.5`, 50 epochs |
| MoleRec | Paper plus release defaults; fixed `dim=64`, `target_ddi=0.06`, 50 epochs |
| RAREMed | Paper multi-stage protocol; SMP 30, SR 30, fine-tune <=50 |
| COGNet | Paper settings; fixed `beam=4`, `max_len=45`, 50 epochs |
| VITA | Official release defaults where the supplied appendix is absent; 100 epochs |
| Carmen | Official release optimizer protocol; <=400 epochs, patience 30 |
| MedAlign | Paper settings plus release cap; <=1000 epochs, patience 20 |

RAREMed fine-tuning follows the official release implementation, where the DDI
term is added with `weight_ddi`. This differs algebraically from the normalized
convex weighting printed in the paper equation and is recorded as an upstream
paper/code discrepancy rather than silently rewriting the released model.

## 4. Search Spaces

All grids use seed 42. Structural choices that define the published method are
kept fixed. The limited budget is spent on optimization, regularization, and
model-specific safety controls.

| Model | Grid | Trials |
|---|---|---:|
| SafeDrug | `lr={1e-4,2e-4,5e-4}` x `target_ddi={0.05,0.06,0.08}` x `kp={0.03,0.05,0.08}` | 27 |
| MoleRec | `lr={3e-4,5e-4,1e-3}` x `dropout={0.5,0.7,0.8}` x `coef={1.0,2.5,5.0}` | 27 |
| RAREMed | `lr={5e-6,1e-5,2e-5}` x `weight_multi={0.01,0.03,0.05}` x `weight_ddi={0.3,0.7}`; fixed `dropout=0.3` | 18 |
| COGNet | `lr={5e-5,1e-4,2e-4}` x `emb_dim={64,128}` x `batch={8,16,32}` | 18 |
| VITA | `lr={5e-4,1e-3,2e-3}` x `batch={8,16,32}` x `gumbel_tau={0.4,0.6}`; fixed `emb_dim=64` | 18 |
| Carmen | `lr={3e-4,5e-4,1e-3}` x `dropout={0.0,0.2,0.4}` x `weight_decay={0,1e-5,1e-4}`; DDI message-dispelling encoder always enabled | 27 |
| MedAlign | `lr={3e-4,5e-4,1e-3}` x `target_ddi={0.05,0.06,0.08}` x `kp={0.05,0.08,0.10}` | 27 |

Total: 162 configurations.

The corrected leakage-free and validation-audited protocol uses the `fairv3_`
configuration prefix. Every successful grid trial must write an unrounded
`validation_metrics.json` for its best validation checkpoint.
Checkpoints and `.done` markers without this prefix were produced under the
older EHR-graph/Carmen or incomplete-validation-artifact contracts and must not
be reused.

## 5. Checkpoint and Early-Stopping Policy

Early-stopping patience does not need to be numerically identical because the
official convergence protocols differ. The comparable experiment contract is:

```text
validation frequency = once per epoch
checkpoint metric    = validation Jaccard
reported checkpoint  = best validation Jaccard checkpoint
test access in grid  = disabled
```

SafeDrug, MoleRec, COGNet, and VITA run their fixed maximum budgets and retain
the best validation checkpoint. Carmen, MedAlign, and RAREMed retain their
release early-stopping mechanisms. Report maximum epoch, actual stopping epoch,
and best epoch in the final appendix.

## 6. Selection Rule

Rank configurations independently within each model:

1. highest validation Jaccard;
2. when the Jaccard difference is below `0.001`, prefer higher validation
   sample-PRAUC;
3. if still tied, prefer lower validation DDI rate.

Threshold search is not a training trial. For multilabel models, apply the
same validation-only threshold grid after selecting a checkpoint:

```text
0.30, 0.35, 0.40, 0.45, 0.50
```

Use either one prespecified fixed threshold for every multilabel model or one
validation-selected threshold per model. Do not mix the two policies in the
same main table.

The current `fairv3` native exports use the paper/release fixed threshold `0.5`
for all five multilabel baselines. A LIRA-Med result evaluated at `0.4` must not
be placed in that same primary comparison row. The immediately executable
policy is to evaluate LIRA-Med at `0.5` for the primary table and report the
all-model `0.4` sensitivity table separately. Autoregressive COGNet and VITA
retain native beam decoding in both tables.

## 7. Final Evaluation

After selecting one configuration per model, freeze it and rerun:

```text
seeds = 42, 142, 242, 342, 442
```

Only the frozen five-seed checkpoints are evaluated on the test set. Save:

- original prediction sets (`y_pred_native`) and ranking scores;
- native/fixed-policy test metrics recomputed by the shared evaluator;
- mean +/- std across five seeds;
- GT-cardinality Top-|Y| diagnostic results;
- train-frequency group results;
- AvgPred, AvgGT, DDI, checkpoints, logs, and resolved configurations.

GT Top-|Y| is oracle-cardinality analysis and must not replace the deployable
main evaluation.

For autoregressive COGNet and VITA, `y_pred_native` is the actual beam-search
output. Their ranking score is used for PRAUC and GT Top-|Y| only; it is never
thresholded to replace the generated medication set.

## 8. RTX 3080 10 GB Execution Policy

The safe default is one training process on the single GPU:

```bash
MAX_JOBS=1
GPU_MIN_FREE_MB=7000
```

Two concurrent jobs are supported but are not recommended for MedAlign,
RAREMed, MoleRec, or Carmen. Parallel jobs on one GPU can increase wall time
and may fail later when dynamic allocations peak.

For a cautious two-job experiment on lighter models:

```bash
BASELINES="cognet safedrug" MAX_JOBS=2 GPU_MIN_FREE_MB=4200 \
bash run_baseline_grid_mimiciii_3080.sh
```

The script prints completed/running/failed/pending counts, GPU memory, elapsed
time, and an observed ETA. It writes one live log per trial and can resume from
completed markers.

## 9. Time Budget

Runtime varies substantially by release. Existing RTX-class logs show MoleRec
at about 288 seconds per epoch, or roughly four hours for one 50-epoch trial.
RAREMed's complete pretrain/fine-tune run was roughly 2.5-3 hours in the
observed run. Other estimates should be recalibrated after the first completed
trial of each model.

| Model | Trials | Rough time/trial | Rough single-GPU budget |
|---|---:|---:|---:|
| MedAlign | 27 | 1.5-5 h, early-stop dependent | 40-135 h |
| RAREMed | 18 | 2.5-3.5 h | 45-63 h |
| Carmen | 27 | 1-3 h, early-stop dependent | 27-81 h |
| MoleRec | 27 | about 4 h | about 108 h |
| COGNet | 18 | 0.8-1.5 h | 14-27 h |
| VITA | 18 | 1.5-3 h | 27-54 h |
| SafeDrug | 27 | 1-2 h | 27-54 h |

The full 162-trial search is therefore approximately 12-22 days on one 3080.
This is a planning range, not a guaranteed runtime. Run one model at a time and
use its first completed trial to update the estimate before committing to the
whole grid.

## 10. Recommended Launch Sequence

The default order is newest to oldest:

```text
MedAlign (2025)
RAREMed (2024)
Carmen (2023)
MoleRec (2023)
COGNet (2022)
VITA (2022)
SafeDrug (2021)
```

Start with a single MedAlign trial to verify dependencies and measure runtime:

```bash
BASELINES="medalign" TRIAL_LIMIT_PER_MODEL=1 MAX_JOBS=1 \
bash run_baseline_grid_mimiciii_3080.sh
```

Then remove `TRIAL_LIMIT_PER_MODEL` to resume and complete all 27 MedAlign
configurations. Completed configurations are skipped automatically.

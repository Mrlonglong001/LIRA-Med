# LIRA-Med Baseline Suite

Seven paper baselines share one experiment contract while retaining their native model, loss, optimizer, checkpoint, and decoding semantics.

## Public entrypoints

```bash
python run_baseline.py list
python run_baseline.py doctor --dataset MIMIC-III --data-root ../../data
python run_baseline.py train --model safedrug --dataset MIMIC-III --seed 42 --device 0
```

Run all seven paper configurations and then execute shared native metrics,
GT Top-|Y|, and train-frequency evaluation:

```bash
chmod +x run_all7_mimiciii_seed42_paper.sh
BASELINE_DATAHUB=/root/LIRA-Med/data \
RUN_ROOT=/root/autodl-tmp/lira_med_baselines_mimiciii_seed42 \
bash run_all7_mimiciii_seed42_paper.sh
```

Each baseline now exposes one native executable named `run.py`:

| Model | Native entrypoint | Prediction mode |
|---|---|---|
| SafeDrug | `SafeDrug-mian/src/run.py` | multilabel threshold |
| MoleRec | `MoleRec-master/src/run.py` | multilabel threshold |
| RAREMed | `RAREMed-main/src/run.py`, `evaluate.py` | multilabel threshold |
| COGNet | `COGNet-master/src/run.py` | autoregressive beam |
| VITA | `VITA-main/codes/run.py` | autoregressive beam |
| Carmen | `Carmen-main/src/run.py` | multilabel threshold |
| MedAlign | `MedAlign-main/src/run.py` | multilabel threshold |

Supporting `.py` files below each model are importable algorithm modules, not additional training entrypoints. They are retained only when the selected paper configuration reaches them.

## Canonical data contract

Every model reads these files from `data/<dataset>/common`:

- `records_final.pkl`;
- `voc_final.pkl`;
- `ddi_A_final.pkl`;
- `atc3toSMILES.pkl`.

MoleRec and MedAlign resolve only their additional molecular/text assets from `molerec` and `medalign`. The doctor hashes duplicate core files in those views and fails if any differs from `common`.

The shared ordered patient split is train first `2/3`, test next `1/6`, validation final `1/6`. Frequency groups and fitted priors must use training patients only.
COGNet and VITA rebuild their EHR medication graph from the training split;
the historical full-data `ehr_adj_final.pkl` is not supplied to either model.

## Outputs

Runs are isolated under:

```text
<output-root>/<dataset>/<model>/<config-id>/seed_<seed>/
  baseline.json
  resolved_config.json
  data_fingerprint.json
  split_manifest.json
  environment.json
  command.json
  train.log
  predictions/
  evaluation/same_metrics.csv
  evaluation/gt_cardinality_top_y_metrics.csv
  evaluation/frequency_group_metrics.csv
  evaluation/gt_cardinality_frequency_group_metrics.csv
  work/
```

GT Top-|Y| is oracle-cardinality analysis and must remain separate from deployable fixed-threshold or native autoregressive results.
Corrected runs use the `fairv3` protocol namespace so that checkpoints from the
older EHR-graph/Carmen or incomplete-validation-artifact contracts are never
resumed silently.

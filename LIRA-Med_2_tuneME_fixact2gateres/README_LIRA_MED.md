# LIRA-Med

Compact experimental package derived from `Exp_2_tuneMOREloss`.

The L3 predictor now uses a shared General endpoint, an all-medication
low-rank Specialist endpoint, and a label-free patient-medication reliability
router. See `README.md` and `run_dynamic_router_search.sh` for the seven-trial
validation-ranked search protocol. The A2 patient residual and the previous
ATC-2 residual feature gate are disabled in this branch.

The selected final model is fixed in `config.py`:

`033_A_train_guidance_lr0p00075_do0p45_b0p55`

The 033 training recipe remains fixed. Ordinary run knobs are:

- `--lr`
- `--dropout`
- `--weight_decay`
- `--epochs`
- `--batch_size`
- `--seed`
- `--benchmark_dir`
- `--output_dir`

The seven-trial screening script changes only its registered router variables;
configuration selection uses validation loss rather than test metrics.

Default final setting:

```bash
lr=0.00075
dropout=0.45
weight_decay=0.0001
more_lrm_beta=0.55  # fixed, not a CLI search knob
drug_emb_strategy=shared_projected
drug_emb_dim=192
loss=BCE + MORE + LIRA reliability guidance
MORE loss=both
```

Run 5 seeds:

```bash
bash run_lira_med_5runs.sh
```

GT-cardinality-controlled Top-|Y|:

```bash
ROOT=/root/autodl-tmp/lira_med_033_5runs bash run_eval_lira_gt_cardinality_topk.sh
```

Frequency-group evaluation:

```bash
ROOT=/root/autodl-tmp/lira_med_033_5runs bash run_eval_lira_frequency_groups.sh
```

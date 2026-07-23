# LIRA-Med

Compact experimental package derived from `Exp_2_tuneMOREloss`.

## Dynamic reliability-routed low-rank predictor

The fixed Head/Non-head expert assignment has been replaced by one General
projection and one rank-r Specialist endpoint shared by all medications. A
patient-medication router interpolates their logits using projected patient and
drug features, General uncertainty, train-only normalized log-frequency, and
label-free longitudinal support (`same drug`, `ATC-1`, `ATC-2`, `ATC-3`).

The former A2 gated patient-space residual (`atc1_repr_adapter`) is disabled in
this branch. The old ATC-2 residual feature gate is also disabled because the
new router is the single mechanism controlling low-rank residual strength.

Run the seven-trial screening search:

```bash
bash run_dynamic_router_search.sh
```

The default screening protocol uses seed 42. It ranks configurations by the
mean best validation loss and labels test metrics as diagnostic only. After
choosing the top validation configurations, repeat each with the fixed seeds:

```bash
ROOT=/root/autodl-tmp/lira_router_top_config \
CONFIG_IDS=R0_default,R3_no_prior_loss \
SEEDS=42,142,242,342,442 RUNS=5 \
bash run_dynamic_router_search.sh
```

All frequency priors are fitted on training patients only. The router never
uses current prescription labels in its forward inputs.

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

The bounded screening script additionally exposes only the router variables
listed by `python main.py run --help` under `dynamic reliability router`.
Do not tune these variables separately on the test set.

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

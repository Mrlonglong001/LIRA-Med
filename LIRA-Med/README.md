# LIRA-Med

Compact final package derived from `Exp_2_tuneMOREloss`.

The selected final model is fixed in `config.py`:

`033_A_train_guidance_lr0p00075_do0p45_b0p55`

Only ordinary comparison-run knobs remain public:

- `--lr`
- `--dropout`
- `--weight_decay`
- `--epochs`
- `--batch_size`
- `--seed`
- `--benchmark_dir`
- `--output_dir`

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

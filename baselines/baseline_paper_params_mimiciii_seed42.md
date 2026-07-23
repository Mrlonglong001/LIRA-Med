# MIMIC-III Seven-Baseline Seed42 Parameters

`run_all7_mimiciii_seed42_paper.sh` uses the public LIRA-Med data entry and the ordered patient split:

- train: first `2/3` patients;
- test: first half of the remainder;
- validation: final half of the remainder;
- expected test set: `1058` patients, `2264` visits, AvgGT `19.774734982332156`.

Every exported prediction matrix must pass the visit-count and AvgGT checks before GT Top-|Y| or frequency-group results are accepted. Frequency groups are fitted from training labels only.

## Final Single-Seed Configuration

| Baseline | Parameters | Source |
|---|---|---|
| SafeDrug | `epochs=50`, `dim=64`, `lr=2e-4`, internal GRU dropout `0.5`, `target_ddi=0.06`, `kp=0.05` | supplied paper |
| MoleRec | `epochs=50`, `dim=64`, `lr=5e-4`, `dropout=0.7`, `target_ddi=0.06`, `coef=2.5` | supplied paper plus official release default for omitted LR/epochs |
| RAREMed | SMP `30` epochs, SR `30` epochs, fine-tune `50` epochs, `embed_dim=512`, `layers=3`, `heads=4`, `lr=1e-5`, `weight_decay=0.1`, `alpha=0.03`, `beta=0.7` | supplied paper; fine-tune budget from release protocol |
| COGNet | `epochs=50`, `dim=64`, `lr=1e-4`, `batch=16`, `beam=4`, `max_len=45` | supplied paper |
| VITA | `epochs=100`, `dim=64`, `lr=1e-3`, `batch=16`, `beam=4`, `max_len=45` | official release defaults; supplied PDF points to an Appendix that is not present |
| Carmen | `epochs=400`, early stop `30`, `dim=64`, `lr=5e-4`, `weight_decay=1e-5`, `target_ddi=0.005`, `kp=0.05` | official release defaults; supplied paper omits the optimizer table |
| MedAlign | up to `1000` epochs with early stop `20`, `dim=64`, `lr=5e-4`, `batch=32`, `lambda=0.95`, `tau=0.08`, `epsilon=0.06` | supplied paper plus release training cap |

All seven runs use experiment seed `42`. This deliberately overrides model-specific paper seeds such as COGNet's `1203`, because this experiment is the common single-seed comparison. The selected configurations should later be rerun on the same final seed set for the paper table.

## Evaluation Semantics

- SafeDrug, MoleRec, RAREMed, Carmen, and MedAlign export sigmoid probabilities.
- COGNet and VITA remain autoregressive. Their dense arrays contain native beam-step ranking scores used only for PRAUC, GT Top-|Y|, and frequency diagnostics.
- GT Top-|Y| uses ground-truth prescription size and is therefore oracle-cardinality analysis, not a deployable decoding rule.
- VITA's upstream release filters patients with fewer than two visits before splitting. The unified protocol instead preserves the shared patient split and evaluates every test visit; this is an explicit comparability deviation.

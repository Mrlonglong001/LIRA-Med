# Baseline Reorganization Audit

## Compression boundary

The active suite keeps one executable `run.py` per baseline. Model modules remain separate only where merging would alter import namespaces, parameter construction order, checkpoint compatibility, or upstream decoding behavior.

Removed from the active tree:

- duplicate launch scripts and generated `__pycache__` files;
- MoleRec's secondary experiment launcher;
- COGNet ablation models and unrelated generic medication models;
- VITA's unrelated generic model collection;
- Carmen's unselected FAGCN/DDI-encoder branches;
- RAREMed copies of COGNet, GAMENet, GBert, LEAP, MICRON, MoleRec, RETAIN, and SafeDrug.

The exact pre-cleanup tree is preserved in `baseline_upstream_snapshot_20260717.zip` at the project root.

## Shared implementation

COGNet and VITA contained byte-identical `layers.py` and `loss.py`. These are now imported from:

- `common/sequence_layers.py`;
- `common/sequence_loss.py`.

Near-duplicate metric, data-loader, and decoding modules were not merged because their small differences are model-specific and behaviorally relevant.

## Data contract

`common/datahub.py` makes `common` the canonical source for records, vocabulary, DDI adjacency, and ATC3-to-SMILES. MoleRec and MedAlign use their own views only for additional assets. SHA-256 equality is enforced for any duplicate core files.

Both MIMIC-III and MIMIC-IV currently pass byte-level alignment across `common`, `molerec`, and `medalign` for all four core files.

## Preserved semantics

- native model forward paths and objectives;
- optimizer and scheduler behavior;
- validation checkpoint selection;
- thresholded multilabel versus autoregressive decoding;
- RAREMed's explicit pretraining and fine-tuning stages;
- model-specific molecular/text inputs;
- ordered patient split and test population.

## Verification

```bash
python -m compileall -q .
python run_baseline.py doctor --dataset MIMIC-III --data-root ../../data
python run_baseline.py doctor --dataset MIMIC-IV --data-root ../../data
python tests/smoke_unified_runner.py
```

Full numerical equivalence still requires one fixed-batch forward/loss comparison and a short deterministic training comparison in the target Linux environment with all baseline dependencies installed.

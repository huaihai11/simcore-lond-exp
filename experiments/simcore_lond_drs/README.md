# SimCore + LOND-DRS Experiment Harness

This directory contains **new runner files only**. It does not modify:
- `external/lond-drs`
- `external/openssl-simcore`

## What This Harness Runs

It executes the exact 5-group protocol with 3 seeds:
- `G0`: LOND-DRS baseline, warmup=`W0`
- `G1`: SimCore init + warmup=`W0`
- `G2`: SimCore init + warmup=`0.25W0`
- `G3`: SimCore init + warmup=`0.5W0`
- `G4`: SimCore init + warmup=`1.5W0`

Warmup is computed as `round(W0 * ratio)`.

It also exports:
- per-run metrics for `best` and `last` checkpoints
- grouped `mean/std`
- `delta_vs_G0`

## Files

- `run_simcore_lond_grid.py`: main runner for the full matrix.
- `convert_simcore_to_lond_init.py`: converts a SimCore checkpoint into a LOND init checkpoint (without editing repos).
- `evaluate_lond_run.py`: evaluates a trained LOND checkpoint and outputs JSON (`Top-1`, `AUROC`, `FPR95`, `ECE`).
- `config.template.json`: editable config template.

## Quick Start

1. Copy config and edit paths:

```powershell
Copy-Item experiments\simcore_lond_drs\config.template.json experiments\simcore_lond_drs\config.local.json
```

2. Fill at least:
- `simcore.checkpoint_template`
- dataset/config/GPU fields

3. Run:

```powershell
python experiments\simcore_lond_drs\run_simcore_lond_grid.py --config experiments\simcore_lond_drs\config.local.json
```

Outputs are written to `output_dir` in config.

## Important Compatibility Note

Current upstream `external/lond-drs` in this workspace uses a CIFAR-oriented `CNN` backbone in `our.py`, while SimCore checkpoints are typically ResNet-style.

- If architectures are incompatible, checkpoint conversion can fail with low matched tensors.
- You can force continuation by setting `simcore.allow_empty_match=true`, but then pretrain transfer is effectively disabled.

Recommended: use a LOND branch/backbone that is key-shape compatible with your SimCore checkpoint for real transfer experiments.

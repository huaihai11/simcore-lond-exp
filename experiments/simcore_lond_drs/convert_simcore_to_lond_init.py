#!/usr/bin/env python
import argparse
import json
import sys
from pathlib import Path
from typing import Dict, Tuple

import torch


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Create a LOND-DRS init checkpoint from a SimCore checkpoint without editing upstream repos."
    )
    p.add_argument("--lond-repo", type=Path, required=True)
    p.add_argument("--simcore-ckpt", type=Path, required=True)
    p.add_argument("--lond-config", type=str, default="config/cifar100.cfg")
    p.add_argument("--synthetic-data", type=str, default="cifar80no")
    p.add_argument("--noise-type", type=str, default="symmetric")
    p.add_argument("--closeset-ratio", type=float, default=0.8)
    p.add_argument("--gpu", type=str, default="0")
    p.add_argument("--net", type=str, default="CNN")
    p.add_argument("--opt", type=str, default="sgd")
    p.add_argument("--lr", type=float, default=0.05)
    p.add_argument("--weight-decay", type=float, default=5e-4)
    p.add_argument("--activation", type=str, default="relu")
    p.add_argument("--low-dim", type=int, default=128)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--min-matched-tensors", type=int, default=1)
    p.add_argument("--allow-empty-match", action="store_true")
    return p.parse_args()


def canonicalize_source_state(raw_state: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    out: Dict[str, torch.Tensor] = {}
    for key, val in raw_state.items():
        k = key
        if k.startswith("module."):
            k = k[len("module.") :]
        out[k] = val

        if k.startswith("backbone.module."):
            out[k[len("backbone.module.") :]] = val
        if k.startswith("backbone."):
            out[k[len("backbone.") :]] = val
        if k.startswith("online_encoder.module."):
            out[k[len("online_encoder.module.") :]] = val
        if k.startswith("online_encoder."):
            out[k[len("online_encoder.") :]] = val
    return out


def target_candidates(target_key: str) -> Tuple[str, ...]:
    cands = [target_key]
    if target_key.startswith("module."):
        cands.append(target_key[len("module.") :])
    if target_key.startswith("backbone."):
        cands.append(target_key[len("backbone.") :])
    if target_key.startswith("module.backbone."):
        cands.append(target_key[len("module.backbone.") :])
    return tuple(dict.fromkeys(cands))


def build_lond_cfg(args: argparse.Namespace):
    sys.path.insert(0, str(args.lond_repo.resolve()))
    from utils.utils import load_from_cfg, set_device

    cfg = load_from_cfg(str((args.lond_repo / args.lond_config).resolve()))
    defaults = {
        "synthetic_data": args.synthetic_data,
        "noise_type": args.noise_type,
        "closeset_ratio": args.closeset_ratio,
        "gpu": args.gpu,
        "seed": 0,
        "net": args.net,
        "batch_size": 128,
        "lr": args.lr,
        "lr_decay": "cosine:50,5e-5,300",
        "warmup_lr": args.lr,
        "warmup_gradual": False,
        "weight_decay": args.weight_decay,
        "opt": args.opt,
        "warmup_epochs": 50,
        "warmup_lr_scale": 1.0,
        "epochs": 300,
        "temperature": 0.1,
        "T": 0.5,
        "alpha": 1.0,
        "n_neighbors": 200,
        "lambda_bcl": 0.3,
        "lambda_con": 0.5,
        "top_k": 3,
        "alpha_id": 0.9,
        "alpha_ood": 0.1,
        "activation": args.activation,
        "low_dim": args.low_dim,
        "start_epoch": 0,
        "resume": "",
        "save_model": False,
        "project": "",
        "log": "SIMCORE_INIT",
        "ablation": False,
    }
    for k, v in defaults.items():
        cfg.set_item(k, v)
    cfg.openset_ratio = 0.0 if cfg.synthetic_data in ["cifar10nc", "cifar100nc"] else 0.2
    dev = set_device(cfg.gpu)
    return cfg, dev


def main() -> None:
    args = parse_args()
    args.lond_repo = args.lond_repo.resolve()
    args.simcore_ckpt = args.simcore_ckpt.resolve()
    args.out = args.out.resolve()

    if not args.lond_repo.exists():
        raise FileNotFoundError(f"LOND repo not found: {args.lond_repo}")
    if not args.simcore_ckpt.exists():
        raise FileNotFoundError(f"SimCore checkpoint not found: {args.simcore_ckpt}")

    cfg, device = build_lond_cfg(args)
    import our as lond_train

    net, optimizer, _, _ = lond_train.build_model_optim_scheduler(cfg, device, build_scheduler=False)
    target_state = net.state_dict()

    ckpt = torch.load(args.simcore_ckpt, map_location="cpu")
    sim_state_raw = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    source_state = canonicalize_source_state(sim_state_raw)

    matched = 0
    copied = []
    for t_key, t_val in target_state.items():
        for cand in target_candidates(t_key):
            if cand in source_state and source_state[cand].shape == t_val.shape:
                target_state[t_key] = source_state[cand]
                copied.append((t_key, cand))
                matched += 1
                break

    net.load_state_dict(target_state, strict=False)
    if matched < args.min_matched_tensors and not args.allow_empty_match:
        raise RuntimeError(
            f"Matched tensors ({matched}) < min-matched-tensors ({args.min_matched_tensors}). "
            "Current upstream repos appear architecture-incompatible for direct transfer."
        )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    init_ckpt = {
        "epoch": 0,
        "arch": cfg.net,
        "state_dict": net.state_dict(),
        "optimizer": optimizer.state_dict(),
    }
    torch.save(init_ckpt, args.out)

    report_path = args.out.with_suffix(args.out.suffix + ".report.json")
    report = {
        "simcore_ckpt": str(args.simcore_ckpt),
        "lond_init_ckpt": str(args.out),
        "matched_tensors": matched,
        "total_target_tensors": len(target_state),
        "copied_examples": copied[:30],
    }
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

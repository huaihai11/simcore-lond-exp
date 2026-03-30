#!/usr/bin/env python
import argparse
import json
import sys
from pathlib import Path
from typing import Dict

import numpy as np
import torch
import torch.nn.functional as F


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate a trained LOND checkpoint and export metrics JSON.")
    p.add_argument("--lond-repo", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--lond-config", type=str, default="config/cifar100.cfg")
    p.add_argument("--synthetic-data", type=str, default="cifar80no")
    p.add_argument("--noise-type", type=str, default="symmetric")
    p.add_argument("--closeset-ratio", type=float, default=0.8)
    p.add_argument("--gpu", type=str, default="0")
    p.add_argument("--net", type=str, default="CNN")
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--opt", type=str, default="sgd")
    p.add_argument("--lr", type=float, default=0.05)
    p.add_argument("--weight-decay", type=float, default=5e-4)
    p.add_argument("--activation", type=str, default="relu")
    p.add_argument("--low-dim", type=int, default=128)
    p.add_argument("--temperature", type=float, default=0.1)
    p.add_argument("--out-json", type=Path, required=True)
    p.add_argument("--ece-bins", type=int, default=15)
    return p.parse_args()


def expected_calibration_error(confs: np.ndarray, correct: np.ndarray, bins: int = 15) -> float:
    if confs.size == 0:
        return float("nan")
    boundaries = np.linspace(0.0, 1.0, bins + 1)
    ece = 0.0
    for i in range(bins):
        lo, hi = boundaries[i], boundaries[i + 1]
        mask = (confs > lo) & (confs <= hi) if i > 0 else (confs >= lo) & (confs <= hi)
        if not np.any(mask):
            continue
        acc_bin = correct[mask].mean()
        conf_bin = confs[mask].mean()
        ece += np.abs(acc_bin - conf_bin) * mask.mean()
    return float(ece)


def build_cfg_and_model(args: argparse.Namespace):
    sys.path.insert(0, str(args.lond_repo.resolve()))
    from utils.utils import load_from_cfg, set_device
    import our as lond_train

    cfg = load_from_cfg(str((args.lond_repo / args.lond_config).resolve()))
    defaults = {
        "synthetic_data": args.synthetic_data,
        "noise_type": args.noise_type,
        "closeset_ratio": args.closeset_ratio,
        "gpu": args.gpu,
        "seed": 0,
        "net": args.net,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "lr_decay": "cosine:50,5e-5,300",
        "warmup_lr": args.lr,
        "warmup_gradual": False,
        "weight_decay": args.weight_decay,
        "opt": args.opt,
        "warmup_epochs": 50,
        "warmup_lr_scale": 1.0,
        "epochs": 300,
        "temperature": args.temperature,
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
        "log": "EVAL",
        "ablation": False,
    }
    for k, v in defaults.items():
        cfg.set_item(k, v)
    cfg.openset_ratio = 0.0 if cfg.synthetic_data in ["cifar10nc", "cifar100nc"] else 0.2
    dev = set_device(cfg.gpu)
    net, _, _, _ = lond_train.build_model_optim_scheduler(cfg, dev, build_scheduler=False)
    return cfg, dev, net, lond_train


@torch.no_grad()
def collect_ece_inputs(test_loader, net, dev) -> Dict[str, np.ndarray]:
    confs = []
    correct = []
    net.eval()
    for sample in test_loader:
        x = sample["data"].to(dev)
        y = sample["label"].to(dev)
        is_open = sample["is_open"].to(dev)
        out = net(x)
        logits_open = out["logits_open"].view(out["logits_open"].size(0), 2, -1)
        prob_open = F.softmax(logits_open, dim=1)
        prob_known = prob_open[:, 1, :]
        targets_known = torch.logical_not(is_open)
        if targets_known.sum() == 0:
            continue
        prob_known = prob_known[targets_known]
        y_known = y[targets_known]
        conf, pred = prob_known.max(dim=1)
        confs.append(conf.detach().cpu().numpy())
        correct.append((pred == y_known).float().detach().cpu().numpy())
    if not confs:
        return {"conf": np.array([]), "correct": np.array([])}
    return {"conf": np.concatenate(confs), "correct": np.concatenate(correct)}


def main() -> None:
    args = parse_args()
    args.lond_repo = args.lond_repo.resolve()
    args.checkpoint = args.checkpoint.resolve()
    args.out_json = args.out_json.resolve()
    if not args.checkpoint.exists():
        raise FileNotFoundError(f"checkpoint not found: {args.checkpoint}")

    cfg, dev, net, lond_train = build_cfg_and_model(args)
    from utils.core import evaluate_ours, evaluate_with_oods_proto
    from utils.loss import OVAAllLoss

    checkpoint = torch.load(args.checkpoint, map_location=dev)
    state_dict = checkpoint["state_dict"] if isinstance(checkpoint, dict) and "state_dict" in checkpoint else checkpoint
    net.load_state_dict(state_dict, strict=False)

    dataset, _, test_loader = lond_train.build_dataset_loader(cfg)
    loss_func = OVAAllLoss().to(dev)
    close_metrics = evaluate_ours(test_loader, loss_func, net, dev)
    open_metrics = evaluate_with_oods_proto(
        test_loader, loss_func, net, dev, cfg, test_proto=True, result_dir=None, epoch=0
    )

    ece_inputs = collect_ece_inputs(test_loader, net, dev)
    ece = expected_calibration_error(ece_inputs["conf"], ece_inputs["correct"], bins=args.ece_bins)
    result = {
        "checkpoint": str(args.checkpoint),
        "n_test_samples": dataset["n_test_samples"],
        "closed_acc_top1": float(close_metrics["test/acc_closed_ova_top1"]),
        "closed_acc_top5": float(close_metrics["test/acc_closed_ova_top5"]),
        "open_auroc_protoova": float(open_metrics["test/open_auroc_protoOVA"]),
        "open_auroc_ova": float(open_metrics["test/open_auroc_ova"]),
        "open_fpr95_protoova": float(open_metrics["test/open_fpr95_protoOVA"]),
        "open_fpr95_ova": float(open_metrics["test/open_fpr95_ova"]),
        "ece": float(ece),
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

#!/usr/bin/env python
import argparse
import csv
import datetime as dt
import json
import re
import shlex
import statistics
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional


@dataclass
class Group:
    name: str
    use_pretrain: bool
    warmup_ratio: float


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run SimCore-pretrain + LOND-DRS warmup-ratio sweep without editing upstream repos.")
    p.add_argument("--config", type=Path, required=True, help="Path to experiment JSON config")
    return p.parse_args()


def run_command(cmd: List[str], cwd: Path) -> None:
    print(f"[CMD] cwd={cwd}\n  {' '.join(shlex.quote(str(x)) for x in cmd)}")
    subprocess.run(cmd, cwd=str(cwd), check=True)


def run_shell_command(command: str, cwd: Path) -> None:
    print(f"[SHELL] cwd={cwd}\n  {command}")
    subprocess.run(command, cwd=str(cwd), shell=True, check=True)


def noise_condition(noise_type: str, closeset_ratio: float) -> str:
    pct = int(round(closeset_ratio * 100))
    if noise_type == "symmetric":
        return f"symm_{pct}"
    return f"asym_{pct}"


def find_latest_run_dir(project_root: Path, log_prefix: str) -> Path:
    candidates = [p for p in project_root.glob(f"{log_prefix}-*") if p.is_dir()]
    if not candidates:
        raise FileNotFoundError(f"No run directory found under {project_root} with prefix {log_prefix}")
    candidates.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return candidates[0]


def find_last_checkpoint(run_dir: Path) -> Path:
    ckpts = []
    for p in run_dir.glob("checkpoint*.pth.tar"):
        if p.name == "checkpoint_best.pth.tar":
            continue
        m = re.match(r"checkpoint(\d+)\.pth\.tar$", p.name)
        if m:
            ckpts.append((int(m.group(1)), p))
    if not ckpts:
        best = run_dir / "checkpoint_best.pth.tar"
        if best.exists():
            return best
        raise FileNotFoundError(f"No checkpoint file found in {run_dir}")
    ckpts.sort(key=lambda x: x[0], reverse=True)
    return ckpts[0][1]


def parse_best_epoch(log_file: Path) -> Optional[int]:
    if not log_file.exists():
        return None
    best_epoch = None
    pattern = re.compile(r"best accuracy:\s*([0-9.]+)\s*@ epoch:\s*(\d+)")
    for line in log_file.read_text(encoding="utf-8", errors="ignore").splitlines():
        m = pattern.search(line)
        if m:
            best_epoch = int(m.group(2))
    return best_epoch


def eval_checkpoint(
    python_exec: str,
    eval_script: Path,
    lond_repo: Path,
    lond_cfg: str,
    synthetic_data: str,
    noise_type: str,
    closeset_ratio: float,
    gpu: str,
    checkpoint: Path,
    out_json: Path,
    net: str,
    batch_size: int,
    opt: str,
    lr: float,
    weight_decay: float,
    activation: str,
    low_dim: int,
    temperature: float,
) -> Dict[str, float]:
    cmd = [
        python_exec,
        str(eval_script),
        "--lond-repo",
        str(lond_repo),
        "--checkpoint",
        str(checkpoint),
        "--lond-config",
        lond_cfg,
        "--synthetic-data",
        synthetic_data,
        "--noise-type",
        noise_type,
        "--closeset-ratio",
        str(closeset_ratio),
        "--gpu",
        gpu,
        "--net",
        net,
        "--batch-size",
        str(batch_size),
        "--opt",
        opt,
        "--lr",
        str(lr),
        "--weight-decay",
        str(weight_decay),
        "--activation",
        activation,
        "--low-dim",
        str(low_dim),
        "--temperature",
        str(temperature),
        "--out-json",
        str(out_json),
    ]
    run_command(cmd, cwd=Path.cwd())
    return json.loads(out_json.read_text(encoding="utf-8"))


def summarize(records: List[Dict], out_csv: Path) -> None:
    metrics = [
        "best_closed_acc_top1",
        "best_open_auroc_protoova",
        "best_open_fpr95_protoova",
        "best_ece",
        "best_epoch",
    ]
    by_group: Dict[str, List[Dict]] = {}
    for r in records:
        by_group.setdefault(r["group"], []).append(r)

    baseline_means = {}
    if "G0" in by_group:
        for m in metrics:
            vals = [x[m] for x in by_group["G0"] if x[m] is not None]
            if vals:
                baseline_means[m] = statistics.mean(vals)

    rows = []
    for group_name, group_records in sorted(by_group.items(), key=lambda x: x[0]):
        row = {
            "group": group_name,
            "n_runs": len(group_records),
        }
        for m in metrics:
            vals = [x[m] for x in group_records if x[m] is not None]
            if vals:
                mean = statistics.mean(vals)
                std = statistics.pstdev(vals) if len(vals) > 1 else 0.0
                row[f"{m}_mean"] = mean
                row[f"{m}_std"] = std
                base = baseline_means.get(m)
                row[f"{m}_delta_vs_G0"] = (mean - base) if base is not None else None
            else:
                row[f"{m}_mean"] = None
                row[f"{m}_std"] = None
                row[f"{m}_delta_vs_G0"] = None
        rows.append(row)

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        fieldnames = list(rows[0].keys()) if rows else ["group", "n_runs"]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def main() -> None:
    args = parse_args()
    cfg = json.loads(args.config.read_text(encoding="utf-8"))

    workspace_root = Path(cfg.get("workspace_root", ".")).resolve()
    python_exec = cfg.get("python_executable", "python")
    lond_repo = (workspace_root / cfg.get("lond_repo", "external/lond-drs")).resolve()
    simcore_repo = (workspace_root / cfg.get("simcore_repo", "external/openssl-simcore")).resolve()
    out_dir = (workspace_root / cfg.get("output_dir", "experiments/simcore_lond_drs/outputs/default")).resolve()

    if not lond_repo.exists():
        raise FileNotFoundError(f"LOND repo not found: {lond_repo}")
    if not simcore_repo.exists():
        raise FileNotFoundError(f"SimCore repo not found: {simcore_repo}")

    seeds = cfg.get("seeds", [123, 231, 312])
    warmup_base = int(cfg.get("warmup_base", 50))
    synthetic_data = cfg.get("synthetic_data", "cifar80no")
    noise_type = cfg.get("noise_type", "symmetric")
    closeset_ratio = float(cfg.get("closeset_ratio", 0.8))
    gpu = str(cfg.get("gpu", "0"))
    top_k = int(cfg.get("top_k", 3))
    epochs = int(cfg.get("epochs", 300))

    net = cfg.get("net", "CNN")
    batch_size = int(cfg.get("batch_size", 128))
    lr = float(cfg.get("lr", 0.05))
    warmup_lr = float(cfg.get("warmup_lr", 0.05))
    opt = cfg.get("opt", "sgd")
    weight_decay = float(cfg.get("weight_decay", 5e-4))
    activation = cfg.get("activation", "relu")
    low_dim = int(cfg.get("low_dim", 128))
    temperature = float(cfg.get("temperature", 0.1))
    T = float(cfg.get("T", 0.5))
    alpha = float(cfg.get("alpha", 1.0))
    n_neighbors = int(cfg.get("n_neighbors", 200))
    lambda_bcl = float(cfg.get("lambda_bcl", 0.3))
    lambda_con = float(cfg.get("lambda_con", 0.5))
    alpha_id = float(cfg.get("alpha_id", 0.9))
    alpha_ood = float(cfg.get("alpha_ood", 0.1))
    lr_decay = cfg.get("lr_decay", "cosine:50,5e-5,300")
    lond_config = cfg.get("lond_config", "config/cifar100.cfg")
    project_prefix = cfg.get("project_prefix", "simcore_lond_ratio_scan")

    groups = [
        Group("G0", use_pretrain=False, warmup_ratio=1.0),
        Group("G1", use_pretrain=True, warmup_ratio=1.0),
        Group("G2", use_pretrain=True, warmup_ratio=0.25),
        Group("G3", use_pretrain=True, warmup_ratio=0.5),
        Group("G4", use_pretrain=True, warmup_ratio=1.5),
    ]

    simcore_cfg = cfg.get("simcore", {})
    simcore_ckpt_template = simcore_cfg.get("checkpoint_template")
    simcore_train_command_template = simcore_cfg.get("train_command_template")
    simcore_train_workdir = (workspace_root / simcore_cfg.get("train_workdir", "external/openssl-simcore")).resolve()
    allow_empty_match = bool(simcore_cfg.get("allow_empty_match", False))
    min_matched = int(simcore_cfg.get("min_matched_tensors", 1))

    convert_script = (workspace_root / "experiments/simcore_lond_drs/convert_simcore_to_lond_init.py").resolve()
    eval_script = (workspace_root / "experiments/simcore_lond_drs/evaluate_lond_run.py").resolve()

    out_dir.mkdir(parents=True, exist_ok=True)
    records = []

    for seed in seeds:
        init_ckpt_path = None
        if any(g.use_pretrain for g in groups):
            if not simcore_ckpt_template:
                raise ValueError("simcore.checkpoint_template is required when using pretrain groups.")
            simcore_ckpt = Path(simcore_ckpt_template.format(seed=seed, workspace_root=str(workspace_root))).expanduser()
            if not simcore_ckpt.is_absolute():
                simcore_ckpt = (workspace_root / simcore_ckpt).resolve()

            if not simcore_ckpt.exists() and simcore_train_command_template:
                command = simcore_train_command_template.format(
                    seed=seed,
                    workspace_root=str(workspace_root),
                    simcore_repo=str(simcore_repo),
                )
                run_shell_command(command, cwd=simcore_train_workdir)

            if not simcore_ckpt.exists():
                raise FileNotFoundError(f"SimCore checkpoint missing for seed {seed}: {simcore_ckpt}")

            init_ckpt_path = (out_dir / "init_ckpts" / f"simcore_seed{seed}.pth.tar").resolve()
            if not init_ckpt_path.exists():
                cmd = [
                    python_exec,
                    str(convert_script),
                    "--lond-repo",
                    str(lond_repo),
                    "--simcore-ckpt",
                    str(simcore_ckpt),
                    "--lond-config",
                    lond_config,
                    "--synthetic-data",
                    synthetic_data,
                    "--noise-type",
                    noise_type,
                    "--closeset-ratio",
                    str(closeset_ratio),
                    "--gpu",
                    gpu,
                    "--net",
                    net,
                    "--opt",
                    opt,
                    "--lr",
                    str(lr),
                    "--weight-decay",
                    str(weight_decay),
                    "--activation",
                    activation,
                    "--low-dim",
                    str(low_dim),
                    "--out",
                    str(init_ckpt_path),
                    "--min-matched-tensors",
                    str(min_matched),
                ]
                if allow_empty_match:
                    cmd.append("--allow-empty-match")
                run_command(cmd, cwd=workspace_root)

        for group in groups:
            warmup_epochs = int(round(warmup_base * group.warmup_ratio))
            run_stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
            run_name = f"{group.name}_s{seed}_{run_stamp}"
            project_name = f"{project_prefix}/{group.name}/seed_{seed}"

            command = [
                python_exec,
                "our.py",
                "--config",
                lond_config,
                "--synthetic-data",
                synthetic_data,
                "--noise-type",
                noise_type,
                "--closeset-ratio",
                str(closeset_ratio),
                "--gpu",
                gpu,
                "--seed",
                str(seed),
                "--net",
                net,
                "--batch-size",
                str(batch_size),
                "--lr",
                str(lr),
                "--warmup-lr",
                str(warmup_lr),
                "--opt",
                opt,
                "--warmup-lr-scale",
                "1",
                "--warmup-epochs",
                str(warmup_epochs),
                "--lr-decay",
                lr_decay,
                "--epochs",
                str(epochs),
                "--activation",
                activation,
                "--low-dim",
                str(low_dim),
                "--temperature",
                str(temperature),
                "--T",
                str(T),
                "--alpha",
                str(alpha),
                "--n-neighbors",
                str(n_neighbors),
                "--lambda-bcl",
                str(lambda_bcl),
                "--lambda-con",
                str(lambda_con),
                "--top-k",
                str(top_k),
                "--alpha-id",
                str(alpha_id),
                "--alpha-ood",
                str(alpha_ood),
                "--project",
                project_name,
                "--log",
                run_name,
                "--save-model",
            ]
            if group.use_pretrain:
                if init_ckpt_path is None:
                    raise RuntimeError(f"Group {group.name} requires pretrain init checkpoint but none was prepared.")
                command.extend(["--resume", str(init_ckpt_path)])

            run_command(command, cwd=lond_repo)

            project_root = lond_repo / "Results" / synthetic_data / noise_condition(noise_type, closeset_ratio) / project_name
            run_dir = find_latest_run_dir(project_root, run_name)
            best_ckpt = run_dir / "checkpoint_best.pth.tar"
            last_ckpt = find_last_checkpoint(run_dir)

            run_output_dir = out_dir / "metrics" / group.name / f"seed_{seed}"
            run_output_dir.mkdir(parents=True, exist_ok=True)
            best_json = run_output_dir / "best.json"
            last_json = run_output_dir / "last.json"

            best_metrics = eval_checkpoint(
                python_exec=python_exec,
                eval_script=eval_script,
                lond_repo=lond_repo,
                lond_cfg=lond_config,
                synthetic_data=synthetic_data,
                noise_type=noise_type,
                closeset_ratio=closeset_ratio,
                gpu=gpu,
                checkpoint=best_ckpt,
                out_json=best_json,
                net=net,
                batch_size=batch_size,
                opt=opt,
                lr=lr,
                weight_decay=weight_decay,
                activation=activation,
                low_dim=low_dim,
                temperature=temperature,
            )
            last_metrics = eval_checkpoint(
                python_exec=python_exec,
                eval_script=eval_script,
                lond_repo=lond_repo,
                lond_cfg=lond_config,
                synthetic_data=synthetic_data,
                noise_type=noise_type,
                closeset_ratio=closeset_ratio,
                gpu=gpu,
                checkpoint=last_ckpt,
                out_json=last_json,
                net=net,
                batch_size=batch_size,
                opt=opt,
                lr=lr,
                weight_decay=weight_decay,
                activation=activation,
                low_dim=low_dim,
                temperature=temperature,
            )

            best_epoch = parse_best_epoch(run_dir / "log.txt")
            record = {
                "group": group.name,
                "seed": seed,
                "pretrain": group.use_pretrain,
                "warmup_ratio": group.warmup_ratio,
                "warmup_epochs": warmup_epochs,
                "run_dir": str(run_dir),
                "best_checkpoint": str(best_ckpt),
                "last_checkpoint": str(last_ckpt),
                "best_epoch": best_epoch,
                "best_closed_acc_top1": best_metrics["closed_acc_top1"],
                "best_open_auroc_protoova": best_metrics["open_auroc_protoova"],
                "best_open_fpr95_protoova": best_metrics["open_fpr95_protoova"],
                "best_ece": best_metrics["ece"],
                "last_closed_acc_top1": last_metrics["closed_acc_top1"],
                "last_open_auroc_protoova": last_metrics["open_auroc_protoova"],
                "last_open_fpr95_protoova": last_metrics["open_fpr95_protoova"],
                "last_ece": last_metrics["ece"],
            }
            records.append(record)

            records_json = out_dir / "records.json"
            records_json.write_text(json.dumps(records, indent=2), encoding="utf-8")

            runs_csv = out_dir / "runs.csv"
            with runs_csv.open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=list(records[0].keys()))
                writer.writeheader()
                for r in records:
                    writer.writerow(r)

            summarize(records, out_dir / "group_summary.csv")

    print(f"Finished. Outputs written to: {out_dir}")


if __name__ == "__main__":
    main()

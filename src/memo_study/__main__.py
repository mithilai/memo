"""Commands for building, running, and analyzing the local MeMo study."""

import argparse
import importlib.metadata
import json
import os
import shlex
import subprocess
import sys

from .data import build_datasets
from .io import ROOT, append_row, gpu_snapshot, load_config, load_dataset, record_run, utc_now, write_json


def plan(config_name, config, prefix):
    commands = []
    adapter_ids = []
    for variant in config["variants"]:
        for seed in config["seeds"]:
            run = f"{prefix}-{variant}-{seed}"
            adapter_ids.append(run)
            commands.append(f"train --config {config_name} --variant {variant} --seed {seed} --run-id {run}")
    baseline = f"{prefix}-baselines"
    commands.append(f"eval --config {config_name} --run-id {baseline}")
    commands.extend(f"eval --config {config_name} --training-id {run} --run-id {run}" for run in adapter_ids)
    if config_name == "study":
        commands.append(f"analyze --baseline-id {baseline} --adapter-ids {' '.join(adapter_ids)} --run-id {prefix}")
    return commands


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    subcommands = cli.add_subparsers(dest="action", required=True)
    subcommands.add_parser("build-data")
    for action in ("plan", "preflight", "train", "eval", "analyze", "matrix"):
        command = subcommands.add_parser(action)
        command.add_argument("--config", choices=("smoke", "study"), default="study")
        if action == "plan":
            command.add_argument("--run-id", help="Prefix for planned run IDs")
        else:
            command.add_argument("--run-id", required=True)
        if action == "train":
            command.add_argument("--variant", choices=("full", "atomic"), required=True)
            command.add_argument("--seed", type=int, required=True)
        if action == "eval":
            command.add_argument("--split", choices=("dev", "test"), default="test")
            command.add_argument("--training-id")
            command.add_argument("--arms", nargs="+")
        if action == "analyze":
            command.add_argument("--baseline-id", required=True)
            command.add_argument("--adapter-ids", nargs="+", required=True)
    args = cli.parse_args()
    os.environ["HF_HUB_OFFLINE"] = "1"
    if args.action == "build-data":
        build_datasets()
        return

    config = load_config(args.config)
    if args.action == "plan":
        _, manifest = load_dataset(config)
        print(json.dumps({"dataset_sha256": manifest, "config": config,
                          "commands": plan(args.config, config, args.run_id or args.config)}, indent=2))
    elif args.action == "matrix":
        _, manifest = load_dataset(config)
        commands = plan(args.config, config, args.run_id)
        with record_run("matrix", args.run_id, config, dataset_sha256=manifest, commands=commands) as run:
            for number, text in enumerate(commands, start=1):
                print(f"[{number}/{len(commands)}] {text}", flush=True)
                append_row(run / "progress.jsonl", {"utc": utc_now(), "command": text, "state": "started"})
                with (run / f"{number:02d}.log").open("w", encoding="utf-8") as log:
                    proc = subprocess.run([sys.executable, "-u", "-m", "memo_study", *shlex.split(text)],
                                          cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
                append_row(run / "progress.jsonl", {"utc": utc_now(), "command": text, "exit_code": proc.returncode})
                proc.check_returncode()
    elif args.action == "preflight":
        from .memory import ask_memory, load_memory

        with record_run("setup", args.run_id, config) as run:
            tokenizer, model = load_memory(config)
            model.eval()
            result = {"memory_model": ask_memory(tokenizer, model, "What is the unknown calibration code?"),
                      "gpu": gpu_snapshot(), "torch": importlib.metadata.version("torch"), "python": sys.version}
            write_json(run / "summary.json", result)
            print(json.dumps(result, indent=2))
    elif args.action == "train":
        from .train import train

        train(config, args.variant, args.seed, args.run_id)
    elif args.action == "eval":
        from .evaluate import evaluate

        evaluate(config, args.split, args.run_id, args.training_id, args.arms)
    else:
        from .analyze import analyze

        analyze(config, args.baseline_id, args.adapter_ids, args.run_id)


if __name__ == "__main__":
    main()

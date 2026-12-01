"""Run missing study jobs while keeping completed jobs and interrupted logs."""

import argparse
import errno
import msvcrt
import os
import re
import shlex
import subprocess
import sys
from datetime import datetime, timezone

import psutil

from memo_study.__main__ import plan
from memo_study.io import ROOT, append_row, digest, load_config, load_dataset, read_json, record_run, utc_now


def study_is_running(prefix):
    workspace = os.path.normcase(str(ROOT))
    for process in psutil.process_iter(("cmdline", "cwd")):
        args = process.info["cmdline"] or []
        cwd = process.info["cwd"]
        if cwd and os.path.normcase(cwd) == workspace and "memo_study" in args and "--run-id" in args:
            run_id = args[args.index("--run-id") + 1:][:1]
            if run_id and (run_id[0] == prefix or run_id[0].startswith(prefix + "-")):
                return True
    return False


def completed(directory, command, config, dataset_hash):
    if not all((directory / name).is_file() for name in ("status.json", "run.json", "summary.json")):
        return False
    if read_json(directory / "status.json")["state"] != "complete":
        return False
    run = read_json(directory / "run.json")
    if run["command"][1:] != command or run["config"] != config or run["dataset_sha256"] != dataset_hash:
        return False
    if command[0] == "train":
        checkpoint = directory / read_json(directory / "summary.json")["adapter"]
        return (checkpoint / "adapter_model.safetensors").is_file()
    if command[0] == "eval":
        if "--training-id" in command:
            train = ROOT / "runs/train" / command[command.index("--training-id") + 1]
            weights = train / read_json(train / "summary.json")["adapter"] / "adapter_model.safetensors"
            if run["adapter_sha256"] != digest(weights):
                return False
        return (directory / "predictions.jsonl").is_file()
    return (directory / "results.tex").is_file()


def choose_attempt(args, config, dataset_hash):
    id_index = args.index("--run-id") + 1
    original = args[id_index]
    parent = ROOT / "runs" / {"train": "train", "eval": "eval", "analyze": "analysis"}[args[0]]
    attempt = 0
    while True:
        candidate = original if not attempt else f"{original}-r{attempt:02d}"
        args[id_index] = candidate
        directory = parent / candidate
        if not directory.exists():
            return candidate, False
        if completed(directory, args, config, dataset_hash):
            return candidate, True
        attempt += 1


def resume(prefix):
    config = load_config("study")
    _, dataset_hash = load_dataset(config)
    selections = {"train": {}, "eval": {}}
    attempt_id = f"{prefix}-{datetime.now(timezone.utc):%Y%m%dT%H%M%S%fZ}"
    with record_run("resume", attempt_id, config, dataset_sha256=dataset_hash, prefix=prefix) as journal:
        for number, planned in enumerate(plan("study", config, prefix), 1):
            args = shlex.split(planned)
            action = args[0]
            original = args[args.index("--run-id") + 1]
            if "--training-id" in args:
                index = args.index("--training-id") + 1
                args[index] = selections["train"][args[index]]
            if action == "analyze":
                index = args.index("--baseline-id") + 1
                args[index] = selections["eval"][args[index]]
                for index in range(args.index("--adapter-ids") + 1, args.index("--run-id")):
                    args[index] = selections["eval"][args[index]]
            chosen, reuse = choose_attempt(args, config, dataset_hash)
            if action in selections:
                selections[action][original] = chosen
            print(f"[{number:02d}] {'Keeping' if reuse else 'Running'} {action} {chosen}", flush=True)
            progress = journal / "progress.jsonl"
            append_row(progress, {"utc": utc_now(), "command": args, "state": "reused" if reuse else "started"})
            if not reuse:
                with (journal / f"{number:02d}.log").open("w", encoding="utf-8") as log:
                    proc = subprocess.run([sys.executable, "-u", "-m", "memo_study", *args],
                                          cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
                append_row(progress, {"utc": utc_now(), "command": args, "exit_code": proc.returncode})
                if proc.returncode:
                    print(f"Job failed. See {journal / f'{number:02d}.log'}", file=sys.stderr)
                    proc.check_returncode()
    print(f"Study complete. Results: {ROOT / 'runs/analysis' / chosen / 'summary.json'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", default="study-v1")
    args = parser.parse_args()
    prefix = args.run_id
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,49}", prefix):
        parser.error("Use 1–50 letters, digits, dashes, or underscores for the study ID.")
    locks = ROOT / "runs/resume"
    locks.mkdir(parents=True, exist_ok=True)
    with (locks / f"{prefix}.lock").open("a+b") as lock:
        lock.seek(0)
        try:
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError as error:
            if error.errno not in {errno.EACCES, errno.EDEADLK}:
                raise
            print(f"Study {prefix} already has an active resume command.")
            return
        if study_is_running(prefix):
            print(f"Study {prefix} is already running. The active job will continue.")
        else:
            resume(prefix)


if __name__ == "__main__":
    main()

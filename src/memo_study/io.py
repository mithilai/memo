"""Run identity, provenance, and append-only observations."""

import hashlib
import importlib.metadata
import json
import platform
import re
import subprocess
import sys
import threading
import traceback
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path


PACKAGE_DIR = Path(__file__).resolve().parent
ROOT = PACKAGE_DIR.parent.parent


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, data):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def read_rows(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def append_row(path, data):
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(data, allow_nan=False) + "\n")


def gpu_snapshot():
    try:
        completed = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,driver_version,memory.total,memory.used,temperature.gpu",
             "--format=csv,noheader,nounits"], capture_output=True, text=True, check=True, timeout=8,
        )
    except (OSError, subprocess.SubprocessError) as error:
        return {"error": str(error)}
    return {"cards": [line.split(", ") for line in completed.stdout.splitlines()],
            "columns": ["name", "driver_version", "vram_total_mib", "vram_used_mib", "temperature_c"]}


def load_config(name):
    return read_json(ROOT / "configs" / f"{name}.json")


def load_dataset(config):
    directory = ROOT / "data" / config["dataset"]
    manifest = read_json(directory / "manifest.json")
    for name, expected in manifest["sha256"].items():
        if digest(directory / name) != expected:
            raise ValueError(f"Locked dataset file changed: {name}")
    return directory, digest(directory / "manifest.json")


@contextmanager
def record_run(stage, run_id, config, **inputs):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}", run_id):
        raise ValueError("Use a run ID containing only letters, digits, dashes, and underscores.")
    directory = ROOT / "runs" / stage / run_id
    directory.mkdir(parents=True, exist_ok=False)
    provenance = {
        "stage": stage, "run_id": run_id, "started_utc": utc_now(),
        "command": sys.argv, "python": sys.version, "platform": platform.platform(),
        "packages": {package.metadata["Name"]: package.version for package in importlib.metadata.distributions()},
        "code_sha256": {f"memo_study/{path.name}": digest(path) for path in sorted(PACKAGE_DIR.glob("*.py"))},
        "uv_lock_sha256": digest(ROOT / "uv.lock") if (ROOT / "uv.lock").exists() else None,
        "gpu_before": gpu_snapshot(), "config": config, **inputs,
    }
    write_json(directory / "run.json", provenance)
    stop = threading.Event()

    def monitor():
        while not stop.wait(2):
            append_row(directory / "gpu_samples.jsonl", {"utc": utc_now(), **gpu_snapshot()})

    sampler = threading.Thread(target=monitor, daemon=True) if stage in ("train", "eval") else None
    if sampler:
        sampler.start()
    try:
        yield directory
    except BaseException:
        write_json(directory / "status.json", {"state": "failed", "ended_utc": utc_now(),
                                                "traceback": traceback.format_exc(), "gpu_after": gpu_snapshot()})
        raise
    else:
        write_json(directory / "status.json", {"state": "complete", "ended_utc": utc_now(),
                                                "gpu_after": gpu_snapshot()})
    finally:
        stop.set()
        if sampler:
            sampler.join()

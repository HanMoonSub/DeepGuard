import hashlib
import json
import os
import platform
import subprocess
import sys
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import torch

MANIFEST_FILE = "run_manifest.json"
LOG_FILE = "console.log"
PACKAGES = [
    "torch",
    "torchvision",
    "timm",
    "albumentations",
    "numpy",
    "pandas",
    "opencv-python",
    "opencv-python-headless",
    "torchmetrics",
    "omegaconf",
    "wandb",
]


def code_sha256(root) -> str:
    """SHA-256 of train_eff_gcvit.py and every .py and .yaml file in deepguard, joined in path order."""
    root = Path(root)
    files = [root / "train_eff_gcvit.py"]
    files += [p for p in (root / "deepguard").rglob("*") if p.suffix in (".py", ".yaml")]
    digest = hashlib.sha256()
    for path in sorted(files, key=lambda p: p.relative_to(root).as_posix()):
        digest.update(path.read_bytes())
    return digest.hexdigest()


def tensor_sha256(tensor: torch.Tensor) -> str:
    return hashlib.sha256(tensor.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def git_state(root) -> dict:
    """Commit of the training code and whether the files differ from it (None without git)."""

    def git(*args):
        result = subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True, check=False)
        return result.stdout.strip() if result.returncode == 0 else None

    commit = git("rev-parse", "HEAD")
    changes = git("status", "--porcelain", "--", "train_eff_gcvit.py", "deepguard")
    return {"commit": commit, "uncommitted_changes": None if changes is None else bool(changes)}


def software_versions() -> dict:
    versions = {
        "python": platform.python_version(),
        "cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
    }
    for name in PACKAGES:
        try:
            versions[name] = version(name)
        except PackageNotFoundError:
            versions[name] = None
    return versions


def optimizer_record(model, optimizer) -> dict:
    """Parameter counts and settings per component. Raises if a trainable parameter is left out."""
    trainable = {id(p): p.numel() for p in model.parameters() if p.requires_grad}
    held = [p for group in optimizer.param_groups for p in group["params"]]
    n_held = sum(p.numel() for p in held)
    if len(held) != len(trainable) or {id(p) for p in held} != set(trainable):
        raise ValueError(
            f"the optimizer holds {n_held:,} parameters, the model trains {sum(trainable.values()):,}"
        )
    return {
        "parameters": sum(p.numel() for p in model.parameters()),
        "trainable_parameters": sum(trainable.values()),
        "optimizer_parameters": n_held,
        "learning_rates": {g["name"]: g.get("initial_lr", g["lr"]) for g in optimizer.param_groups},
        "optimizer_groups": [
            {
                "component": g["name"],
                "lr": g.get("initial_lr", g["lr"]),
                "weight_decay": g["weight_decay"],
                "tensors": len(g["params"]),
                "parameters": sum(p.numel() for p in g["params"]),
            }
            for g in optimizer.param_groups
        ],
    }


def write_manifest(run_dir, record: dict):
    text = json.dumps(record, indent=2, ensure_ascii=False)
    (Path(run_dir) / MANIFEST_FILE).write_text(text + "\n", encoding="utf-8")


class _Tee:
    """Writes to the console and to the log file."""

    def __init__(self, stream, log):
        self._stream = stream
        self._log = log
        self._secret = os.environ.get("WANDB_API_KEY")

    def write(self, text):
        self._stream.write(text)
        self._log.write(text.replace(self._secret, "***") if self._secret else text)
        self._log.flush()  # a killed run keeps everything printed so far
        return len(text)

    def flush(self):
        self._stream.flush()

    def __getattr__(self, name):
        return getattr(self._stream, name)


def start_console_log(run_dir):
    """From here on, everything printed (tracebacks included) is also kept in the run folder."""
    log = (Path(run_dir) / LOG_FILE).open("a", encoding="utf-8")
    sys.stdout = _Tee(sys.stdout, log)
    sys.stderr = _Tee(sys.stderr, log)

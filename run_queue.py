"""Trains the planned FF++ runs one after another (see train_eff_gcvit.py)."""

import argparse
import subprocess
import sys
from pathlib import Path

from deepguard.utils.runs import (
    FULL_EPOCHS,
    GCVIT_LRS,
    NAN_FILE,
    RUN_MODELS,
    RUN_NAME,
    count_epochs,
)

TRAIN_SCRIPT = Path(__file__).resolve().parent / "train_eff_gcvit.py"
SMOKE_EPOCHS = 2


def planned_runs(stage, lr_name=None):
    if stage == "smoke":
        return [f"{s}_L1_2025" for s in RUN_MODELS] + ["full_L0_2025", "full_L1_2026"]
    if stage == "L":
        return [f"full_{lr}_{seed}" for lr in GCVIT_LRS for seed in (2025, 2026)]
    return [f"{s}_{lr_name}_{seed}" for s in RUN_MODELS for seed in (2025, 2026, 2027)]


def train_command(name, root_dir, runs_dir, epochs, originals):
    structure, lr_name, seed = name.split("_")
    l_block_lr, h_block_lr = GCVIT_LRS[lr_name]
    command = [
        sys.executable, str(TRAIN_SCRIPT),
        "--dataset", "ff++",
        "--root-dir", str(root_dir),
        "--runs-dir", str(runs_dir),
        "--model-ver", RUN_MODELS[structure],
        "--seed", seed,
        "--l-block-lr", str(l_block_lr),
        "--h-block-lr", str(h_block_lr),
        "--epochs", str(epochs),
    ]  # fmt: skip
    return command + (["--originals", *originals] if originals else [])


def set_aside(run_dir):
    """Keeps an interrupted run under a new name; it is trained again from epoch 1."""
    n = 1
    while (target := run_dir.with_name(f"{run_dir.name}_interrupted{n}")).exists():
        n += 1
    run_dir.rename(target)
    print(f"{run_dir.name}: interrupted, kept as {target.name}")


def run_queue(names, root_dir, runs_dir, epochs, originals=None):
    stopped = [
        p.parent.name
        for p in sorted(runs_dir.glob(f"*/{NAN_FILE}"))
        if RUN_NAME.fullmatch(p.parent.name)
    ]
    if stopped:
        raise SystemExit(f"stopped by NaN/Inf, rename the folder first: {stopped}")

    for i, name in enumerate(names, 1):
        run_dir = runs_dir / name
        if run_dir.exists():
            done = count_epochs(run_dir)
            if done > epochs:
                raise SystemExit(f"{name}: {done} epochs, expected {epochs}")
            if done == epochs:
                print(f"[{i}/{len(names)}] {name}: already complete, skipped")
                continue
            set_aside(run_dir)

        print(f"[{i}/{len(names)}] {name}: training", flush=True)
        command = train_command(name, root_dir, runs_dir, epochs, originals)
        code = subprocess.run(command, check=False).returncode
        if code != 0 or count_epochs(run_dir) != epochs:
            raise SystemExit(f"{name}: failed (exit code {code}); the queue stops here")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", required=True, choices=["smoke", "L", "M"])
    parser.add_argument("--root-dir", required=True, type=Path)
    parser.add_argument("--runs-dir", type=Path, help="exp/smoke_t4 for smoke, else exp/runs")
    parser.add_argument("--lr-name", choices=list(GCVIT_LRS), help="Value chosen in L (stage M)")
    parser.add_argument("--originals", nargs="+", help="Original numbers of the pairs (stage smoke)")
    args = parser.parse_args()

    smoke = args.stage == "smoke"
    if (args.stage == "M") != bool(args.lr_name):
        parser.error("--lr-name is needed for stage M only")
    if smoke != bool(args.originals):
        parser.error("--originals is needed for stage smoke only")

    runs_dir = args.runs_dir or Path("exp") / ("smoke_t4" if smoke else "runs")
    print(f"runs folder: {runs_dir.resolve()}")
    epochs = SMOKE_EPOCHS if smoke else FULL_EPOCHS
    run_queue(planned_runs(args.stage, args.lr_name), args.root_dir, runs_dir, epochs, args.originals)


if __name__ == "__main__":
    main()

import csv
import math
import re
from pathlib import Path

# Names and values fixed by the FF++ re-training plan
FULL_EPOCHS = 20
RUN_MODELS = {
    "full": "ms_eff_gcvit_b0",
    "high": "high_eff_gcvit_b0",
    "rawlow": "raw_low_eff_gcvit_b0",
    "parammatch": "param_match_high_eff_gcvit_b0",
    "simplefusion": "simple_fusion_eff_gcvit_b0",
    "backbone": "eff_b0",
}
GCVIT_LRS = {  # (l_block_lr, h_block_lr)
    "L0": (1e-4, 2e-4),
    "L1": (2e-4, 4e-4),
    "L2": (5e-4, 5e-4),
}
RUN_NAME = re.compile(r"[a-z]+_(L\d|299)_\d{4}")  # does not match renamed folders

EPOCHS_FILE = "epochs.csv"
NAN_FILE = "stopped_nan.txt"
EPOCH_COLS = ["epoch", "train_loss", "valid_loss", "valid_auc", "order_sha256"]


def run_name(model_ver: str, l_block_lr: float, h_block_lr: float, seed: int) -> str:
    """{structure}_{lr name}_{seed}; anything outside the plan is an error."""
    structures = [s for s, m in RUN_MODELS.items() if m == model_ver]
    lr_names = [n for n, lrs in GCVIT_LRS.items() if lrs == (l_block_lr, h_block_lr)]
    if not structures or not lr_names:
        raise ValueError(
            f"not in the plan: {model_ver}, l_block_lr={l_block_lr}, h_block_lr={h_block_lr}"
        )
    return f"{structures[0]}_{lr_names[0]}_{seed}"


def append_epoch(run_dir, **row):
    path = Path(run_dir) / EPOCHS_FILE
    is_new = not path.exists()
    with path.open("a", newline="") as f:
        writer = csv.DictWriter(f, EPOCH_COLS)
        if is_new:
            writer.writeheader()
        writer.writerow(row)


def count_epochs(run_dir) -> int:
    path = Path(run_dir) / EPOCHS_FILE
    if not path.exists():
        return 0
    with path.open(newline="") as f:
        return sum(1 for _ in csv.DictReader(f))


def stop_if_not_finite(run_dir, epoch: int, name: str, value: float):
    """Leaves NAN_FILE in the run folder and raises if the loss is NaN or Inf."""
    if math.isfinite(value):
        return
    message = f"epoch {epoch}: {name} = {value}"
    (Path(run_dir) / NAN_FILE).write_text(message + "\n")
    raise FloatingPointError(message)

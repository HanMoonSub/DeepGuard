"""Training for the official-split FF++ experiments (instruction T-1).

One run:
    python train_eff_gcvit.py --root-dir <merged crops> --model-ver ms_eff_gcvit_b0 --lr L1 --seed 2025
A list of runs, one after another:
    python train_eff_gcvit.py --root-dir <merged crops> --auto full:L1:2025 high:L1:2025

The W&B key is read from the WANDB_API_KEY environment variable.
"""

import argparse
import hashlib
import json
import math
import os
import platform
import random
import re
import subprocess
import sys
from pathlib import Path

import albumentations
import numpy as np
import pandas as pd
import timm
import torch
import wandb
from colorama import Fore, Style
from omegaconf import OmegaConf
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from deepguard.data import (
    CutMixDeepFakeDataset,
    class_imbalance_handle,
    get_train_transforms,
    get_valid_transforms,
)
from deepguard.models.ms_eff_gcvit import MultiScaleEffGCViT
from deepguard.models.xception import XceptionDetector
from deepguard.optimizer import build_ms_eff_gcvit_optimizer
from deepguard.scheduler import fetch_scheduler
from deepguard.utils import AverageMeter, build_metrics, seed_everything

c_ = Fore.BLUE
s_ = Style.BRIGHT
r_ = Style.RESET_ALL

ROOT_DIR = Path(__file__).resolve().parent
DEFAULT_OUT_DIR = "/content/drive/MyDrive/deepguard-exp/exp/runs"
EPOCHS = 20
NUM_WORKERS = 2
VAL_FAKE_SEED = 2718
SEEDS = (2025, 2026, 2027)
# (low-level, high-level) GCViT learning rates. No other values are allowed.
LR_CHOICES = {"L0": (1e-4, 2e-4), "L1": (2e-4, 4e-4), "L2": (5e-4, 5e-4)}
ARCHS = {
    # run-name architecture: (model version, parameter count used only as a check)
    "full": ("ms_eff_gcvit_b0", 8_699_723),
    "high": ("high_eff_gcvit_b0", 6_943_501),
    "rawlow": ("raw_low_eff_gcvit_b0", 6_950_005),
    "parammatch": ("param_match_high_eff_gcvit_b0", 8_793_613),
    "simplefusion": ("simple_fusion_eff_gcvit_b0", 3_655_589),
    "backbone": ("eff_b0", 3_647_549),
    "xception": ("xception", 20_809_001),
}
ARCH_OF = {version: arch for arch, (version, _) in ARCHS.items()}
RUN_NAME = re.compile(r"^[a-z]+_(L\d|299)_\d{4}$")


class NonFiniteLoss(RuntimeError):
    pass


def sha256(data) -> str:
    if isinstance(data, str):
        data = data.encode("utf-8")
    return hashlib.sha256(data).hexdigest()


def frame_keys(df) -> str:
    return "\n".join(f"{v}/{i}" for v, i in zip(df["vid"], df["frame_idx"]))


def code_sha256() -> str:
    files = [ROOT_DIR / "train_eff_gcvit.py"]
    for pattern in ("*.py", "*.yaml"):
        files += (ROOT_DIR / "deepguard").rglob(pattern)
    files.sort(key=lambda p: p.relative_to(ROOT_DIR).as_posix())
    return sha256(b"".join(p.read_bytes() for p in files))


def git_output(*args) -> str:
    result = subprocess.run(
        ["git", *args], cwd=ROOT_DIR, capture_output=True, text=True, check=True
    )
    return result.stdout.strip()


def write_atomic(path: Path, text: str):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


class Tee:
    """Copy everything printed (including progress bars) into the run log."""

    def __init__(self, stream, log):
        self.stream, self.log = stream, log

    def write(self, text):
        self.stream.write(text)
        self.log.write(text)
        self.log.flush()

    def flush(self):
        self.stream.flush()
        self.log.flush()

    def __getattr__(self, name):
        return getattr(self.stream, name)


def load_frames(root_dir: str, videos_file: str | None):
    """Read the merged frame list and build the absolute image/landmark paths."""
    df = pd.read_csv(os.path.join(root_dir, "train_frame_metadata.csv"), dtype=str)
    if df.isna().any().any():
        raise ValueError("empty values in train_frame_metadata.csv")
    if set(df["split"]) != {"train", "val"}:
        raise ValueError(f"split must be train and val only, got {set(df['split'])}")
    if videos_file:
        videos = pd.read_csv(videos_file, dtype=str)["vid"]
        missing = sorted(set(videos) - set(df["vid"]))
        if missing:
            raise ValueError(f"videos not in the frame list: {missing}")
        df = df[df["vid"].isin(videos)]

    df = df.assign(frame_idx=df["frame_idx"].astype(int))
    df["label"] = df["label"].map({"REAL": 0, "FAKE": 1})
    if df["label"].isna().any():
        raise ValueError("unknown label")
    root = Path(root_dir)
    keys = [f"{v}/{i}" for v, i in zip(df["vid"], df["frame_idx"])]
    df["img_path"] = [str(root / "crops" / f"{k}.png") for k in keys]
    df["landmark_path"] = [str(root / "landmarks" / f"{k}.npy") for k in keys]
    return df


def fixed_split(df, seed: int):
    """Train: sorted, then shuffled once by the seed. Val: the same list for every run."""
    df = df.sort_values(["vid", "frame_idx"]).reset_index(drop=True)
    train = df[df["split"] == "train"].sample(frac=1, random_state=seed)

    val = df[df["split"] == "val"]
    real = val[val["label"] == 0]
    fake = val[val["label"] == 1].sample(n=len(real), random_state=VAL_FAKE_SEED)
    val = pd.concat([real, fake])
    return train.reset_index(drop=True), val.reset_index(drop=True)


def seed_worker(worker_id):
    q = torch.initial_seed() % 2**32
    random.seed(q)
    np.random.seed(q)
    torch.utils.data.get_worker_info().dataset.transforms.set_random_seed(q)


class Trainer:
    """DeepFake Classification Model Training"""

    def __init__(self, model, cfg, run_dir: Path):

        self.cfg = cfg
        self.run_dir = run_dir
        self.model = model.to(cfg.device)

        # ======= Loss =======
        self.best_loss = float("inf")
        self.best_epoch = None
        self.first_batch_sha256 = None
        self.criterion = getattr(nn, cfg.train.loss)()
        self.train_epoch_loss = AverageMeter()
        self.valid_epoch_loss = AverageMeter()

        # ======= Metrics =======
        base_metrics = build_metrics(cfg.device, task="binary")
        self.train_metrics = base_metrics.clone(prefix="train_")
        self.valid_metrics = base_metrics.clone(prefix="valid_")

        # ======= Optimizer =======
        self.optimizer = build_ms_eff_gcvit_optimizer(self.model, cfg)
        optimized = sum(p.numel() for g in self.optimizer.param_groups for p in g["params"])
        trainable = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        if optimized != trainable:
            raise ValueError(f"optimizer holds {optimized} of {trainable} parameters")
        self.start_lr = {g["name"]: g["lr"] for g in self.optimizer.param_groups}
        print(f"start learning rates: {self.start_lr}")
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.cfg.train.use_amp)

        # ======= Scheduler ========
        self.scheduler = fetch_scheduler(self.optimizer, cfg)

        # ======= Gradient Watch =======
        wandb.watch(self.model, log='all', log_freq = 100)

        print(f"{c_}{s_}\n✅ Trainer initialized | Device: {cfg.device}\n{r_}")

    def _save_checkpoint(self, path: Path):
        tmp = path.with_suffix(".tmp")
        torch.save(self.model.state_dict(), tmp)
        os.replace(tmp, path)

    def fit(self, train_df, valid_df):
        # ====== Calculate Ratio Real[0]/Fake[1] ======
        real_train_df = train_df[train_df[self.cfg.label_col] == 0].reset_index(drop=True)
        fake_train_df = train_df[train_df[self.cfg.label_col] == 1].reset_index(drop=True)
        n_splits = int(np.ceil(len(fake_train_df) / len(real_train_df)))

        # ====== Valid Dataset, DataLoader ======
        valid_ds = CutMixDeepFakeDataset(
                        meta_df = valid_df,
                        img_size = self.cfg.model.img_size,
                        transforms = get_valid_transforms,
                        mixup_prob = 0.,
                        cutout_prob = 0.,
                        )
        valid_loader = DataLoader(
                        valid_ds,
                        shuffle = False,
                        batch_size = self.cfg.train.valid_bs,
                        num_workers = NUM_WORKERS,
                        pin_memory = True,
                        drop_last = False,
        )

        rows = []
        ckpt_path = self.run_dir / f"{self.cfg.run_id}.bin"
        print(f"{c_}{s_}\n🚀 Starting Training for {self.cfg.train.epochs}...{r_}")
        for epoch in range(1, self.cfg.train.epochs + 1):
            print(f"{c_}{s_}\n{'#' * 25}\n🌙 Epoch [{epoch}/{self.cfg.train.epochs}]\n{'#' * 25}{r_}")

            # ====== Handling Class Imbalance =======
            k = (epoch - 1) % n_splits

            balanced_df = class_imbalance_handle(real_train_df, fake_train_df, k)

            # ====== Train Dataset, DataLoader ======
            train_ds = CutMixDeepFakeDataset(
                        meta_df = balanced_df,
                        img_size = self.cfg.model.img_size,
                        transforms = get_train_transforms,
                        cutout_prob = self.cfg.train.cutout_prob,
                        mixup_prob = self.cfg.train.mixup_prob,
                        mixup_alpha = self.cfg.train.mixup_alpha,
            )
            # Data order and augmentation depend only on the seed and the epoch,
            # not on how many random numbers the model initialization used.
            v = self.cfg.seed * 1000 + epoch
            order = torch.randperm(
                len(train_ds), generator=torch.Generator().manual_seed(v)
            ).tolist()
            order_sha256 = sha256(frame_keys(balanced_df.iloc[order]))
            train_loader = DataLoader(
                        train_ds,
                        sampler = order,
                        batch_size = self.cfg.train.train_bs,
                        num_workers = NUM_WORKERS,
                        persistent_workers = False,
                        generator = torch.Generator().manual_seed(v),
                        worker_init_fn = seed_worker,
                        pin_memory = True,
                        drop_last = False,
            )

            # ====== Training / Validation ======
            train_loss, train_metrics = self.train_one_epoch(train_loader)
            valid_loss, valid_metrics = self.valid_one_epoch(valid_loader)
            if not (math.isfinite(train_loss) and math.isfinite(valid_loss)):
                raise NonFiniteLoss(f"train_loss={train_loss}, valid_loss={valid_loss}")

            # ====== Scheduler ======
            self.scheduler.step()

            # ====== Wandb Logging ======
            wandb.log({"train_loss": train_loss,
                       "valid_loss": valid_loss,
                       **train_metrics,
                       **valid_metrics,})

            # ====== Checkpoint: lowest valid_loss ======
            if valid_loss < self.best_loss:
                print(f"🎊{s_} Best Score Updated! ({self.best_loss:.5f} -> {valid_loss:.5f}){r_}")
                self.best_loss, self.best_epoch = valid_loss, epoch
                self._save_checkpoint(ckpt_path)

            rows.append({
                "epoch": epoch,
                "train_loss": train_loss,
                "valid_loss": valid_loss,
                "valid_auc": float(valid_metrics["valid_auc"]),
                "order_sha256": order_sha256,
            })
            write_atomic(self.run_dir / "epochs.csv", pd.DataFrame(rows).to_csv(index=False))

            print(f"{c_}{s_}📉 Train Loss: {train_loss:.4f} | Valid Loss: {valid_loss:.4f}{r_}")

    def _lr_for(self, component):
        return next((g['lr'] for g in self.optimizer.param_groups if g.get('name') == component), None)

    def train_one_epoch(self, loader):
        self.model.train()
        
        # ====== reset loss, metric ======
        self.train_epoch_loss.reset()
        self.train_metrics.reset()
        
        pbar = tqdm(enumerate(loader), total=len(loader), desc=f"Training for {self.cfg.dataset}")
        for step, (imgs, labels) in pbar:
            if step == 0 and self.first_batch_sha256 is None:
                self.first_batch_sha256 = sha256(imgs.numpy().tobytes())
                print(f"first batch input sha256: {self.first_batch_sha256}")
            imgs = imgs.to(self.cfg.device) # (B,C,H,W)
            labels = labels.to(self.cfg.device).float() # (B,)
        
            # ====== Auto Mixed Precision ======
            with torch.amp.autocast(device_type="cuda", enabled=self.cfg.train.use_amp):
                preds = self.model(imgs) # (B,1)
                preds = preds.view(-1) # (B,)
                loss = self.criterion(preds, labels)
                loss = loss / self.cfg.train.n_accumulate

            if not torch.isfinite(loss):
                raise NonFiniteLoss(f"train_loss is {loss.item()} at step {step}")
            
            if self.cfg.train.use_amp:
                self.scaler.scale(loss).backward()
            else:
                loss.backward()
            
            # ====== Gradient Accumulation ======
            if (step + 1) % self.cfg.train.n_accumulate == 0 or (step + 1) == len(loader):
                if self.cfg.train.use_amp:
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                else:
                    self.optimizer.step()
            
                self.optimizer.zero_grad()
            
            preds_sig = torch.sigmoid(preds).detach()
            self.train_epoch_loss.update(loss.item() * self.cfg.train.n_accumulate, imgs.size(0))
            self.train_metrics.update(preds_sig, labels.int())

            avg_loss = self.train_epoch_loss.avg
            avg_metrics = self.train_metrics.compute()
        
            # ====== Learning Rate ======
            lr_by_component = {
                'backbone_lr': self._lr_for('backbone'),
                'l_gcvit_lr': self._lr_for('l_gcvit'),
                'h_gcvit_lr': self._lr_for('h_gcvit'),
                'head_lr': self._lr_for('head'),
            }

            # ====== Calculate GPU Memory Usage =======
            mem = torch.cuda.memory_reserved() / 1E9 if torch.cuda.is_available() else 0

            # ====== Display Info ======
            postfix = {
                'train_loss': f'{avg_loss:.4f}',
                'train_acc': f'{avg_metrics["train_acc"]:.4f}',
                'train_auc': f'{avg_metrics["train_auc"]:.4f}',
                'train_precision': f'{avg_metrics["train_precision"]:.4f}',
                'train_recall': f'{avg_metrics["train_recall"]:.4f}',
                'train_f1': f'{avg_metrics["train_f1"]:.4f}',
                **{k: f'{v:.1e}' for k, v in lr_by_component.items() if v is not None},
                'gpu_mem': f'{mem:.1f} GB',
            }
            pbar.set_postfix(postfix)
            
        torch.cuda.empty_cache()
        return avg_loss, avg_metrics
    
    @torch.no_grad()
    def valid_one_epoch(self, loader): 
        self.model.eval()
        
        # ====== reset loss, metric ======
        self.valid_epoch_loss.reset()
        self.valid_metrics.reset()
        
        pbar = tqdm(enumerate(loader), total=len(loader), desc=f"Validation for {self.cfg.dataset}")
        
        for steps, (imgs, labels) in pbar:
            imgs = imgs.to(self.cfg.device)
            labels = labels.to(self.cfg.device).float()
            
            preds = self.model(imgs) #(B,1)
            preds = preds.view(-1) # (B,)
            loss = self.criterion(preds, labels)
            
            preds_sig = torch.sigmoid(preds)
            self.valid_epoch_loss.update(loss.item(), imgs.size(0))
            self.valid_metrics.update(preds_sig, labels.int())
            
            avg_loss = self.valid_epoch_loss.avg
            avg_metrics = self.valid_metrics.compute()  
                        
            # ====== Calculate GPU Memory Usage =======
            mem = torch.cuda.memory_reserved() / 1E9 if torch.cuda.is_available() else 0
            
            # ====== Display Info ======
            pbar.set_postfix(
                valid_loss = f'{avg_loss:.4f}',
                valid_acc = f'{avg_metrics["valid_acc"]:.4f}',
                valid_auc = f'{avg_metrics["valid_auc"]:.4f}',
                valid_precision = f'{avg_metrics["valid_precision"]:.4f}',
                valid_recall = f'{avg_metrics["valid_recall"]:.4f}',
                valid_f1 = f'{avg_metrics["valid_f1"]:.4f}',
                gpu_mem = f'{mem:.1f} GB'
            )
            
        torch.cuda.empty_cache()
        return avg_loss, avg_metrics 
            
        
    def __str__(self):
        return "DeepFake Classification Trainer"


def train_run(args, arch: str, lr_name: str, seed: int):
    model_ver, expected_params = ARCHS[arch]
    name = f"{arch}_{lr_name}_{seed}"
    run_dir = Path(args.out_dir) / name
    if run_dir.exists():
        raise SystemExit(f"{run_dir} already exists; nothing was overwritten")

    cfg = OmegaConf.load(ROOT_DIR / "deepguard" / "config" / model_ver / "ff++.yaml")
    cfg.device = "cuda:0" if torch.cuda.is_available() else "cpu"
    cfg.label_col = "label"
    cfg.seed = seed
    cfg.run_id = name
    cfg.train.epochs = args.epochs
    cfg.train.patience = EPOCHS  # no early stopping
    if arch != "xception":
        cfg.train.l_block_lr, cfg.train.h_block_lr = LR_CHOICES[lr_name]

    seed_everything(seed)
    frames = load_frames(args.root_dir, args.videos)
    train_df, valid_df = fixed_split(frames, seed)

    run_dir.mkdir(parents=True)
    log = open(run_dir / "console.log", "w", encoding="utf-8")  # noqa: SIM115
    sys.stdout, sys.stderr = Tee(sys.__stdout__, log), Tee(sys.__stderr__, log)
    try:
        model = XceptionDetector() if arch == "xception" else MultiScaleEffGCViT(**cfg.model)
        seed_everything(seed)

        parameters = sum(p.numel() for p in model.parameters())
        if parameters != expected_params:
            raise ValueError(f"{arch}: {parameters} parameters, expected {expected_params}")

        wandb.init(
            project=f"{model_ver}_ff++",
            name=name,
            config=OmegaConf.to_container(cfg, resolve=True),
        )
        trainer = Trainer(model, cfg, run_dir)
        manifest = {
            "run": name,
            "arch": arch,
            "model_ver": model_ver,
            "seed": seed,
            "config": OmegaConf.to_container(cfg, resolve=True),
            "start_lr": trainer.start_lr,
            "commit": git_output("rev-parse", "HEAD"),
            "uncommitted_changes": git_output("status", "--porcelain", "-uno"),
            "code_sha256": code_sha256(),
            "val_sha256": sha256(frame_keys(valid_df)),
            "versions": {
                "python": platform.python_version(),
                "torch": torch.__version__,
                "cuda": torch.version.cuda,
                "timm": timm.__version__,
                "albumentations": albumentations.__version__,
                "numpy": np.__version__,
                "pandas": pd.__version__,
            },
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "parameters": parameters,
            "train_frames": len(train_df),
            "val_frames": len(valid_df),
            "videos_file": args.videos,
            "origin_ids": sorted({i for v in set(frames["vid"]) for i in v.split("_")[-2:] if len(i) == 3})
            if args.videos
            else None,
        }
        write_atomic(run_dir / "run_manifest.json", json.dumps(manifest, indent=2))

        trainer.fit(train_df, valid_df)

        manifest["best_epoch"] = trainer.best_epoch
        manifest["best_valid_loss"] = trainer.best_loss
        manifest["first_batch_sha256"] = trainer.first_batch_sha256
        write_atomic(run_dir / "run_manifest.json", json.dumps(manifest, indent=2))
        wandb.finish()
    except NonFiniteLoss as error:
        (run_dir / "stopped_nan.txt").write_text(f"{error}\n", encoding="utf-8")
        print(f"STOPPED: {error}")
        wandb.finish(exit_code=1)
        raise SystemExit(1) from error
    finally:
        sys.stdout, sys.stderr = sys.__stdout__, sys.__stderr__
        log.close()


def parse_spec(spec: str):
    """"full:L1:2025" or "xception:299:2025"."""
    arch, lr_name, seed = spec.split(":")
    valid_lr = ("299",) if arch == "xception" else tuple(LR_CHOICES)
    if arch not in ARCHS or lr_name not in valid_lr or int(seed) not in SEEDS:
        raise SystemExit(f"invalid run: {spec}")
    return arch, lr_name, int(seed)


def finished_epochs(run_dir: Path) -> int:
    path = run_dir / "epochs.csv"
    return len(pd.read_csv(path)) if path.exists() else 0


def run_list(args, specs):
    """Run one after another; keep interrupted folders and never retry a NaN run."""
    runs = [parse_spec(spec) for spec in specs]
    out_dir = Path(args.out_dir)
    stopped = [
        p.parent.name
        for p in out_dir.glob("*/stopped_nan.txt")
        if RUN_NAME.match(p.parent.name)
    ]
    if stopped:
        raise SystemExit(f"rename these NaN/Inf folders first: {stopped}")

    for arch, lr_name, seed in runs:
        name = f"{arch}_{lr_name}_{seed}"
        run_dir = out_dir / name
        if finished_epochs(run_dir) == args.epochs:
            print(f"skip {name}: already complete")
            continue
        if run_dir.exists():
            number = 1
            while (out_dir / f"{name}_interrupted{number}").exists():
                number += 1
            run_dir.rename(out_dir / f"{name}_interrupted{number}")
            print(f"kept the interrupted run as {name}_interrupted{number}")

        command = [
            sys.executable, str(ROOT_DIR / "train_eff_gcvit.py"),
            "--root-dir", args.root_dir,
            "--model-ver", ARCHS[arch][0],
            "--seed", str(seed),
            "--epochs", str(args.epochs),
            "--out-dir", args.out_dir,
        ]
        if arch != "xception":
            command += ["--lr", lr_name]
        if args.videos:
            command += ["--videos", args.videos]
        if subprocess.run(command, check=False).returncode != 0:
            raise SystemExit(f"{name} failed; the remaining runs were not started")


def main():
    parser = argparse.ArgumentParser(description="Official-split FF++ training")
    parser.add_argument("--root-dir", required=True, help="Merged crops and frame list")
    parser.add_argument("--model-ver", choices=list(ARCH_OF))
    parser.add_argument("--dataset", default="ff++", choices=["ff++"])
    parser.add_argument("--seed", type=int, choices=SEEDS)
    parser.add_argument("--lr", choices=list(LR_CHOICES), help="GCViT learning rates")
    parser.add_argument("--auto", nargs="+", metavar="ARCH:LR:SEED")
    # For the 2-epoch check only (T-2); leave unset for the real runs.
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--videos", help="CSV with a vid column: train on these only")
    parser.add_argument("--out-dir", default=DEFAULT_OUT_DIR)
    args = parser.parse_args()

    if args.auto:
        run_list(args, args.auto)
        return
    if not (args.model_ver and args.seed):
        parser.error("--model-ver and --seed are required (or use --auto)")
    arch = ARCH_OF[args.model_ver]
    if arch == "xception":
        if args.lr:
            parser.error("--lr is not used by Xception")
        lr_name = "299"
    else:
        if not args.lr:
            parser.error("--lr is required")
        lr_name = args.lr
    train_run(args, arch, lr_name, args.seed)


if __name__ == "__main__":
    main()

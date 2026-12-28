import os
from datetime import datetime
import sys
from pathlib import Path
import re
import time
import wandb
import argparse
import numpy as np
import pandas as pd
from typing import List
import webbrowser
from omegaconf import OmegaConf
from tqdm import tqdm
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from deepguard.data import (
    NUM_WORKERS,
    build_epoch_loader,
    class_imbalance_handle,
    fixed_split,
    frames_sha256,
    read_split_frames,
    select_originals,
    split_data, 
)
from deepguard.data import (
    CutMixDeepFakeDataset, 
    get_train_transforms, 
    get_valid_transforms
)
from deepguard.utils import (
    seed_everything, 
    AverageMeter, 
    build_metrics, 
    EarlyStopping
)
from deepguard.utils.record import (
    code_sha256,
    git_state,
    optimizer_record,
    software_versions,
    start_console_log,
    tensor_sha256,
    write_manifest,
)
from deepguard.utils.runs import (
    FULL_EPOCHS,
    append_epoch,
    run_name,
    stop_if_not_finite,
)
from deepguard.optimizer import (
    build_ms_eff_gcvit_optimizer, 
    add_to_optim_groups
)
from deepguard.scheduler import (
    fetch_scheduler
)
from deepguard.models.ms_eff_gcvit import MultiScaleEffGCViT
from colorama import Fore, Style

c_ = Fore.BLUE
s_ = Style.BRIGHT
r_ = Style.RESET_ALL

ROOT_DIR = Path(__file__).resolve().parent
LOG_INTERVAL = 10  # seconds between progress bar updates, which all go to console.log

class Trainer:
    """DeepFake Classification Model Training"""
    
    def __init__(self, model, cfg):
        
        self.cfg = cfg
        self.model = model.to(cfg.device)
        
        # ======= Loss =======
        self.best_loss = float("inf")
        self.criterion = getattr(nn, cfg.train.loss)()
        self.train_epoch_loss = AverageMeter()
        self.valid_epoch_loss = AverageMeter()
        
        # ======= Early Stopping ======
        self.early_stopping = EarlyStopping(
            patience = cfg.train.patience,
            min_delta = cfg.train.min_delta,
        )
        
        # ======= Metrics =======
        base_metrics = build_metrics(cfg.device, task="binary")
        self.train_metrics = base_metrics.clone(prefix="train_")
        self.valid_metrics = base_metrics.clone(prefix="valid_")
        
        # ======= Optimizer =======
        self.optimizer = build_ms_eff_gcvit_optimizer(self.model, cfg)
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.cfg.train.use_amp)
        
        # ======= Scheduler ========
        self.scheduler = fetch_scheduler(self.optimizer, cfg)
        
        # ======= Gradient Watch =======
        wandb.watch(self.model, log='all', log_freq = 100)
        
        print(f"{c_}{s_}\n✅ Trainer initialized | Device: {cfg.device}\n{r_}")
    
    def _save_checkpoint(self, ckpt_path, loss, epoch, metrics):
        
        # Save locally only (overwrites the previous best); the wandb artifact is logged once after training
        # A crash while writing must not damage the previous best file
        tmp_path = f"{ckpt_path}.tmp"
        torch.save(self.model.state_dict(), tmp_path)
        os.replace(tmp_path, ckpt_path)
        self.best_meta = {"epoch": epoch, "loss": loss, **metrics}

    def _log_best_artifact(self, ckpt_path):
        artifact = wandb.Artifact(
            name = self.cfg.wandb_artifact_name, 
            type = 'model',
            metadata = self.best_meta
            )
        artifact.add_file(ckpt_path)
        wandb.log_artifact(artifact, aliases=['best'])
    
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
        
        print(f"{c_}{s_}\n🚀 Starting Training for {self.cfg.train.epochs}...{r_}")
        for epoch in range(1, self.cfg.train.epochs + 1):
            self.epoch = epoch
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
            train_loader, order_sha256 = build_epoch_loader(
                        train_ds, self.cfg.seed, epoch, self.cfg.train.train_bs
            )
            print(f"order_sha256: {order_sha256}")
            
            # ====== Training / Validation ======
            train_loss, train_metrics = self.train_one_epoch(train_loader)
            valid_loss, valid_metrics = self.valid_one_epoch(valid_loader)
            
            # ====== Scheduler ======
            if isinstance(self.scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                self.scheduler.step(valid_loss)
            else:
                self.scheduler.step()
                
            # ====== Wandb Logging ======
            wandb.log({"train_loss": train_loss,
                       "valid_loss": valid_loss,
                       **train_metrics,
                       **valid_metrics,})
            
            # ====== Checkpoint ======
            ckpt_path = os.path.join(self.cfg.run_dir, f"{self.cfg.run_id}.bin")
            if valid_loss < self.best_loss:
                print(f"🎊{s_} Best Score Updated! ({self.best_loss:.5f} -> {valid_loss:.5f}){r_}")
                self.best_loss = valid_loss
                self._save_checkpoint(ckpt_path, valid_loss, epoch, valid_metrics)
            
            print(f"{c_}{s_}📉 Train Loss: {train_loss:.4f} | Valid Loss: {valid_loss:.4f}{r_}")

            # Written after the checkpoint: a full epochs.csv means a finished run
            append_epoch(self.cfg.run_dir, epoch=epoch, train_loss=train_loss, valid_loss=valid_loss,
                         valid_auc=float(valid_metrics["valid_auc"]), order_sha256=order_sha256)

            # ====== Early Stopping ======
            if self.early_stopping(valid_loss):
                print(f"{c_}{s_}🛑 Early stopping triggered! Training stopped.{r_}")
                break

        self._log_best_artifact(ckpt_path)
        self.model.load_state_dict(torch.load(ckpt_path, map_location=self.cfg.device))
        return self.model

    def _lr_for(self, component):
        return next((g['lr'] for g in self.optimizer.param_groups if g.get('name') == component), None)

    @staticmethod
    def _print_time(name, start, batch_ends):
        # The first batch (starting the workers, warming up the GPU) and the closing of the
        # workers are kept apart, so the rest can be scaled to the full data
        first, last = batch_ends[0] - start, batch_ends[-1]
        rest = f"{(last - batch_ends[0]) / (len(batch_ends) - 1):.4f}" if len(batch_ends) > 1 else "-"
        print(f"{name}_time: {len(batch_ends)} batches, first {first:.3f} s, then {rest} s/batch, "
              f"closing {time.perf_counter() - last:.3f} s")

    def train_one_epoch(self, loader):
        self.model.train()
        
        # ====== reset loss, metric ======
        self.train_epoch_loss.reset()
        self.train_metrics.reset()
        
        pbar = tqdm(enumerate(loader), total=len(loader), desc=f"Training for {self.cfg.dataset}", mininterval=LOG_INTERVAL)
        start, batch_ends = time.perf_counter(), []
        for step, (imgs, labels) in pbar:
            if self.epoch == 1 and step == 0:
                print(f"first_batch_sha256: {tensor_sha256(imgs)} {tuple(imgs.shape)}")
            imgs = imgs.to(self.cfg.device) # (B,C,H,W)
            labels = labels.to(self.cfg.device).float() # (B,)
        
            # ====== Auto Mixed Precision ======
            with torch.amp.autocast(device_type="cuda", enabled=self.cfg.train.use_amp):
                preds = self.model(imgs) # (B,1)
                preds = preds.view(-1) # (B,)
                loss = self.criterion(preds, labels)
                loss = loss / self.cfg.train.n_accumulate
            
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
            stop_if_not_finite(self.cfg.run_dir, self.epoch, "train_loss", avg_loss)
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
            pbar.set_postfix(postfix, refresh=False)
            batch_ends.append(time.perf_counter())
            
        self._print_time("train", start, batch_ends)
        torch.cuda.empty_cache()
        return avg_loss, avg_metrics
    
    @torch.no_grad()
    def valid_one_epoch(self, loader): 
        self.model.eval()
        
        # ====== reset loss, metric ======
        self.valid_epoch_loss.reset()
        self.valid_metrics.reset()
        
        pbar = tqdm(enumerate(loader), total=len(loader), desc=f"Validation for {self.cfg.dataset}", mininterval=LOG_INTERVAL)
        
        start, batch_ends = time.perf_counter(), []
        for step, (imgs, labels) in pbar:
            imgs = imgs.to(self.cfg.device)
            labels = labels.to(self.cfg.device).float()
            
            preds = self.model(imgs) #(B,1)
            preds = preds.view(-1) # (B,)
            loss = self.criterion(preds, labels)
            
            preds_sig = torch.sigmoid(preds)
            self.valid_epoch_loss.update(loss.item(), imgs.size(0))
            self.valid_metrics.update(preds_sig, labels.int())
            
            avg_loss = self.valid_epoch_loss.avg
            stop_if_not_finite(self.cfg.run_dir, self.epoch, "valid_loss", avg_loss)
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
                gpu_mem = f'{mem:.1f} GB',
                refresh = False,
            )
            batch_ends.append(time.perf_counter())
            
        self._print_time("valid", start, batch_ends)
        torch.cuda.empty_cache()
        return avg_loss, avg_metrics 
            
        
    def __str__(self):
        return "DeepFake Classification Trainer"
        

def main():
    parser = argparse.ArgumentParser(description="Multi-Scale EffGCViT Training")
   
    parser.add_argument("--root-dir", required=True)
    parser.add_argument("--model-ver", default="ms_eff_gcvit_b0", choices=[
        'ms_eff_gcvit_b0', 'high_eff_gcvit_b0', 'low_eff_gcvit_b0', 'eff_b0', 'raw_low_eff_gcvit_b0', 'simple_fusion_eff_gcvit_b0', 'param_match_high_eff_gcvit_b0', 'ms_eff_gcvit_v2_h_b0', 'ms_eff_gcvit_v2_l_b0',
        'ms_eff_gcvit_b5', 'high_eff_gcvit_b5', 'low_eff_gcvit_b5', 'eff_b5',
    ])
    parser.add_argument("--dataset", default="celeb_df_v2", choices=["celeb_df_v2","ff++","kodf"])
    
    parser.add_argument("--seed", default=2025, type=int)
    parser.add_argument("--debug", action="store_true")
    
    # FF++ re-training plan: only the structure, seed and GCViT learning rates change
    parser.add_argument("--l-block-lr", type=float)
    parser.add_argument("--h-block-lr", type=float)
    # 2-epoch check only
    parser.add_argument("--epochs", default=FULL_EPOCHS, type=int)
    parser.add_argument("--originals", nargs="+", help="Use only the pairs made of these original numbers")
    parser.add_argument("--runs-dir", default="exp/runs", type=Path)
    
    # Metadata
    parser.add_argument("--label-col", default='label', type=str)
    parser.add_argument("--img-col", default='img_path', type=str)
    parser.add_argument("--landmark-col", default='landmark_path', type=str)
    parser.add_argument("--ori-vid-col", default='ori_vid', type=str)
    parser.add_argument("--group-col", default='pid', type=str)
    parser.add_argument("--crop-dir", default='crops', type=str)
    parser.add_argument("--landmark-dir", default="landmarks", type=str)
        
    parser.add_argument("--result-info", default=True, type=bool)
    
    args = parser.parse_args()
    if args.debug and args.dataset == "ff++":
        parser.error("--debug re-splits the data, which ff++ does not allow")
    if not os.environ.get("WANDB_API_KEY"):
        parser.error("set the WANDB_API_KEY environment variable")
    is_check = args.epochs != FULL_EPOCHS or args.originals
    if args.dataset != "ff++" and (is_check or args.l_block_lr or args.h_block_lr):
        parser.error("--epochs, --originals and the block learning rates are for ff++ only")
    if is_check and not args.runs_dir.name.startswith(("smoke_", "test_")):
        parser.error("check runs must be saved in a smoke_ or test_ folder")
    seed_everything(args.seed)
    config_path = ROOT_DIR / "deepguard" / "config" / args.model_ver / f"{args.dataset}.yaml"

    cfg = OmegaConf.load(config_path)
    cfg.device = "cuda:0" if torch.cuda.is_available() else 'cpu'
    cfg.label_col = args.label_col
    cfg.seed = args.seed

    if args.dataset == "ff++":
        cfg.run_id = run_name(args.model_ver, args.l_block_lr, args.h_block_lr, args.seed)
        cfg.train.l_block_lr = args.l_block_lr
        cfg.train.h_block_lr = args.h_block_lr
        # Set before the Trainer is built: the scheduler length comes from epochs
        cfg.train.epochs = args.epochs
        cfg.train.patience = FULL_EPOCHS
    else:
        # DG_{dataset}_{scale}_{arm}_{seed}_{yyyymmdd}
        arm = {"ms": "full", "high": "high", "low": "low", "eff": "backbone"}[args.model_ver.split("_")[0]]
        scale = args.model_ver.split("_")[-1]
        cfg.run_id = f"DG_{args.dataset}_{scale}_{arm}_{args.seed}_{datetime.now():%Y%m%d}"
    cfg.wandb_artifact_name = cfg.run_id
    run_dir = args.runs_dir / cfg.run_id
    if run_dir.exists():
        raise SystemExit(f"{run_dir} already exists; nothing was changed")
    cfg.run_dir = str(run_dir)
    code = {**git_state(ROOT_DIR), "code_sha256": code_sha256(ROOT_DIR)}
    if args.dataset == "ff++" and code["commit"] is None:
        raise SystemExit(f"{ROOT_DIR} has no readable git commit, which the run record needs")
    
    # ==================== Build MetaData ==================================
    meta_path = os.path.join(args.root_dir, "train_frame_metadata.csv")
    if args.dataset == "ff++":
        meta_df = read_split_frames(meta_path)
        if args.originals:
            meta_df = select_originals(meta_df, args.originals)
    else:
        meta_df = pd.read_csv(meta_path, dtype={args.ori_vid_col: str})
    meta_df[args.label_col] = meta_df[args.label_col].map({"REAL": 0, "FAKE": 1})
    meta_df[args.img_col] = meta_df.apply(lambda x: os.path.join(args.root_dir, f"{args.crop_dir}/{x['vid']}/{x['frame_idx']}.png"), axis=1)
    meta_df[args.landmark_col] = meta_df.apply(lambda x: os.path.join(args.root_dir, f"{args.landmark_dir}/{x['vid']}/{x['frame_idx']}.npy"), axis=1)
    
    # =================== Run Folder ==================================
    wandb.login()  # reads WANDB_API_KEY
    run_dir.mkdir(parents=True)
    start_console_log(run_dir)
    print(f"run: {cfg.run_id} | {code}")

    # ==================== Build Dataset ==================================
    if args.dataset == "ff++":
        # Official pair split: fixed for every run, never re-split by seed
        train_df, valid_df = fixed_split(meta_df, args.seed, args.label_col)
    else:
        train_df, valid_df = split_data(meta_df=meta_df, seed=args.seed, label_col=args.label_col, 
                                        ori_vid=args.ori_vid_col, dataset=args.dataset, 
                                        group_col=args.group_col, debug=args.debug)
    val_sha256 = frames_sha256(valid_df)
    print(f"val_sha256: {val_sha256}")
    
    # ==================== Build Model ===============================
    model = MultiScaleEffGCViT(**cfg.model)
    # Initialization uses a different amount of random numbers in each architecture
    seed_everything(args.seed)
    
    # =================== Setting Weighted & Bias ======================
    run = wandb.init(
        project = f"{args.model_ver}_{args.dataset}",
        name= cfg.wandb_artifact_name,
        config = OmegaConf.to_container(cfg, resolve=True),
    )
    
    # =================== Training ============================
    trainer = Trainer(model, cfg)
    record = {
        "run_name": cfg.run_id,
        "started_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        **code,
        "val_sha256": val_sha256,
        "originals": sorted(args.originals) if args.originals else None,
        "frames": {
            name: {"rows": len(df), "videos": df["vid"].nunique(),
                   "splits": sorted(df["split"].unique()) if "split" in df else None}
            for name, df in (("train", train_df), ("val", valid_df))
        },
        **optimizer_record(trainer.model, trainer.optimizer),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "versions": software_versions(),
        "config": OmegaConf.to_container(cfg, resolve=True),
    }
    write_manifest(run_dir, record)
    print(f"optimizer parameters: {record['optimizer_parameters']:,} = trainable parameters")
    trainer.fit(train_df, valid_df)
    
    run.finish()
  
if __name__ == "__main__":
    main()

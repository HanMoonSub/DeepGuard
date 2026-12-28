import hashlib
import random

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset, get_worker_info

VAL_FAKE_SEED = 2718
NUM_WORKERS = 2


def frames_sha256(df: pd.DataFrame) -> str:
    """SHA-256 of the "vid/frame_idx" lines in row order."""
    lines = (f"{vid}/{idx}" for vid, idx in zip(df["vid"], df["frame_idx"]))
    return hashlib.sha256("\n".join(lines).encode()).hexdigest()


def read_split_frames(path) -> pd.DataFrame:
    """Reads the merged FF++ frame list, which must have a train/val split column."""
    df = pd.read_csv(path, dtype=str)
    if df.isna().any().any():
        raise ValueError(f"{path}: empty values")
    if set(df["split"]) != {"train", "val"}:
        raise ValueError(f"{path}: splits must be train and val, got {sorted(set(df['split']))}")
    if set(df["label"]) != {"REAL", "FAKE"}:
        raise ValueError(f"{path}: unexpected labels {sorted(set(df['label']))}")
    df["frame_idx"] = df["frame_idx"].astype(int)
    if df.duplicated(["vid", "frame_idx"]).any():
        raise ValueError(f"{path}: duplicated (vid, frame_idx)")
    return df


def fixed_split(meta_df: pd.DataFrame, seed: int, label_col: str = "label"):
    """Returns (train_df, valid_df) from the split column (labels: 0 REAL, 1 FAKE).

    Rows are sorted first, so the order of the CSV does not matter. Train is shuffled
    once with the training seed. Val is the same for every run: all real frames, then
    as many fake frames drawn with VAL_FAKE_SEED, not shuffled.
    """
    meta_df = meta_df.sort_values(["vid", "frame_idx"])

    train_df = meta_df[meta_df["split"] == "train"]
    train_df = train_df.sample(frac=1, random_state=seed).reset_index(drop=True)

    val = meta_df[meta_df["split"] == "val"]
    real, fake = val[val[label_col] == 0], val[val[label_col] == 1]
    fake = fake.sample(n=len(real), random_state=VAL_FAKE_SEED)
    valid_df = pd.concat([real, fake], ignore_index=True)

    return train_df, valid_df


def _seed_worker(worker_id: int):
    seed = torch.initial_seed() % 2**32
    random.seed(seed)
    np.random.seed(seed)
    # Albumentations keeps its own generators, which np.random.seed does not reach
    get_worker_info().dataset.transforms.set_random_seed(seed)


def build_epoch_loader(dataset: Dataset, seed: int, epoch: int, batch_size: int):
    """Train loader whose order and augmentation depend only on (seed, epoch).

    It uses its own generators: the global one has advanced by a different amount in
    each architecture, because weight initialization consumes it.

    Returns:
        tuple[DataLoader, str]: The loader and the SHA-256 of the frame order it uses.
    """
    value = seed * 1000 + epoch
    order = torch.randperm(
        len(dataset), generator=torch.Generator().manual_seed(value)
    ).tolist()
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        sampler=order,
        num_workers=NUM_WORKERS,
        generator=torch.Generator().manual_seed(value),
        worker_init_fn=_seed_worker,
        persistent_workers=False,
        pin_memory=True,
        drop_last=False,
    )
    return loader, frames_sha256(dataset.meta_df.iloc[order])


def select_originals(meta_df: pd.DataFrame, originals) -> pd.DataFrame:
    """Keeps only the videos made from the given original pairs (2-epoch check).

    A pair has 2 originals and 10 fakes, so 6 videos are expected per original.
    """
    originals = set(originals)
    # "011" is an original; "0_011_805" is {type}_{target}_{source}
    keep = [
        originals.issuperset(vid.split("_")[1:] if "_" in vid else [vid])
        for vid in meta_df["vid"]
    ]
    selected = meta_df[keep]
    n_videos = selected["vid"].nunique()
    if n_videos != 6 * len(originals) or set(selected["split"]) != {"train", "val"}:
        raise ValueError(
            f"{sorted(originals)}: need complete train and val pairs with crops, "
            f"got {n_videos} videos in {sorted(set(selected['split']))}"
        )
    return selected

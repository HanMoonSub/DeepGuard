import hashlib

import cv2
import numpy as np
import pandas as pd
import pytest
import torch

from deepguard.data import (
    CutMixDeepFakeDataset,
    build_epoch_loader,
    class_imbalance_handle,
    fixed_split,
    frames_sha256,
    get_train_transforms,
    read_split_frames,
)

PAIRS = {"train": [("011", "805"), ("020", "344")], "val": [("033", "097")]}
SOURCES = ["Deepfakes", "Face2Face", "FaceShifter", "FaceSwap", "NeuralTextures"]


@pytest.fixture(scope="module")
def root(tmp_path_factory):
    """Synthetic crops: 36 videos x 3 frames."""
    root = tmp_path_factory.mktemp("ffpp")
    rng = np.random.default_rng(0)
    rows = []
    for split, pairs in PAIRS.items():
        for a, b in pairs:
            videos = [(v, v, "original", "REAL") for v in (a, b)]
            for t, source in enumerate(SOURCES):
                videos += [(f"{t}_{x}_{y}", x, source, "FAKE") for x, y in ((a, b), (b, a))]
            for vid, ori, source, label in videos:
                for kind in ("crops", "landmarks"):
                    (root / kind / vid).mkdir(parents=True)
                for idx in (2, 14, 100):
                    img = rng.integers(0, 255, (64, 64, 3), dtype=np.uint8)
                    cv2.imwrite(str(root / "crops" / vid / f"{idx}.png"), img)
                    np.save(root / "landmarks" / vid / f"{idx}.npy", rng.uniform(10, 50, (5, 2)))
                    rows.append((vid, ori, source, idx, label, split))
    cols = ["vid", "ori_vid", "source", "frame_idx", "label", "split"]
    pd.DataFrame(rows, columns=cols).to_csv(root / "train_frame_metadata.csv", index=False)
    return root


@pytest.fixture(scope="module")
def meta(root):
    df = read_split_frames(root / "train_frame_metadata.csv")
    df["label"] = df["label"].map({"REAL": 0, "FAKE": 1})
    for col, kind, ext in (("img_path", "crops", "png"), ("landmark_path", "landmarks", "npy")):
        df[col] = [f"{root}/{kind}/{v}/{i}.{ext}" for v, i in zip(df["vid"], df["frame_idx"])]
    return df


def train_set(meta, seed, epoch=1):
    train_df, _ = fixed_split(meta, seed)
    real, fake = (train_df[train_df["label"] == k].reset_index(drop=True) for k in (0, 1))
    return CutMixDeepFakeDataset(
        class_imbalance_handle(real, fake, epoch - 1),
        [32, 32],
        get_train_transforms,
        cutout_prob=0.5,
        mixup_prob=0.25,
        mixup_alpha=0.4,
    )


def one_epoch(meta, seed, epoch=1):
    loader, order = build_epoch_loader(train_set(meta, seed, epoch), seed, epoch, 16)
    batches = list(loader)
    return order, torch.cat([b[0] for b in batches]), torch.cat([b[1] for b in batches])


def test_ids_stay_strings(meta):
    assert "011" in set(meta["vid"]) and "011" in set(meta["ori_vid"])


def test_split_column_is_used(meta):
    train_df, valid_df = fixed_split(meta, 2025)
    assert set(train_df["split"]) == {"train"} and len(train_df) == 24 * 3
    assert set(valid_df["split"]) == {"val"}
    assert valid_df["label"].tolist() == [0] * 6 + [1] * 6


def test_csv_row_order_does_not_matter(meta):
    for a, b in zip(fixed_split(meta, 2025), fixed_split(meta.sample(frac=1, random_state=1), 2025)):
        pd.testing.assert_frame_equal(a, b)


def test_only_train_depends_on_seed(meta):
    (train_a, val_a), (train_b, val_b) = fixed_split(meta, 2025), fixed_split(meta, 2026)
    assert frames_sha256(val_a) == frames_sha256(val_b)
    assert frames_sha256(train_a) != frames_sha256(train_b)


def test_same_inputs_whatever_the_global_rng(meta):
    torch.manual_seed(1)
    np.random.seed(1)
    order_a, x_a, y_a = one_epoch(meta, 2025)
    torch.rand(1234)
    np.random.rand(99)
    order_b, x_b, y_b = one_epoch(meta, 2025)
    assert order_a == order_b
    assert torch.equal(x_a, x_b) and torch.equal(y_a, y_b)


def test_order_changes_with_epoch_and_seed(meta):
    runs = [(2025, 1), (2025, 2), (2026, 1), (2027, 1)]
    assert len({one_epoch(meta, s, e)[0] for s, e in runs}) == len(runs)


def test_hash_is_the_sampler_order(meta):
    ds = train_set(meta, 2025)
    loader, order = build_epoch_loader(ds, 2025, 1, 16)
    rows = [ds.meta_df.iloc[i] for i in loader.sampler]
    text = "\n".join(f"{r['vid']}/{r['frame_idx']}" for r in rows)
    assert order == hashlib.sha256(text.encode()).hexdigest()
    assert sorted(loader.sampler) == list(range(len(ds)))
    assert loader.num_workers == 2 and not loader.persistent_workers


@pytest.mark.parametrize("edit", ["test_split", "duplicate", "empty"])
def test_bad_lists_are_rejected(root, tmp_path, edit):
    df = pd.read_csv(root / "train_frame_metadata.csv", dtype=str)
    if edit == "test_split":
        df.loc[0, "split"] = "test"
    elif edit == "duplicate":
        df = pd.concat([df, df.iloc[:1]])
    else:
        df.loc[0, "ori_vid"] = None
    df.to_csv(tmp_path / "bad.csv", index=False)
    with pytest.raises(ValueError):
        read_split_frames(tmp_path / "bad.csv")

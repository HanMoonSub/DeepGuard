import os
import argparse
import pandas as pd
from pathlib import Path
import json
from itertools import combinations

base_dir = Path(__file__).resolve().parent
label2id = {
    'Deepfakes': '0_',
    'Face2Face': '1_',
    'FaceShifter': '2_',
    'FaceSwap': '3_',
    'NeuralTextures': '4_'
}

def generate_metadata(root_dir: str) -> pd.DataFrame:
    
    """
    FaceForensics++ metadata 
    Columns:
        label(str): Ground truth label ('FAKE' or 'TRUE')
        frame_cnt(int): Total number of frames in the video
        d_vid(str): Duplicated Video name for each deepfake model
        source(str): Deepfake model name(e.g., FaceSwap, Face2Face)
        ori_vid: Video name used for manipulation
        ori_frame_cnt: Total number of frames in the original video
        vid(str): Unique Video name
    """

    df = pd.read_csv(os.path.join(root_dir, "csv/FF++_Metadata.csv"))
    df = df[['File Path', 'Label', 'Frame Count']].rename(columns={'Frame Count': 'frame_cnt', 'Label': 'label'})

    df['d_vid'] = df['File Path'].apply(lambda x: str(Path(x).stem))
    df['source'] = df['File Path'].apply(lambda x: str(Path(x).parent.name))
    df['ori_vid'] = df['d_vid'].apply(lambda x: x.split("_")[0].zfill(3))

    df = df[df['source'] != "DeepFakeDetection"].drop(columns=['File Path']).reset_index(drop=True)
    
    ref_df = df[['d_vid', 'frame_cnt']].drop_duplicates('d_vid')
    df = df.merge(
        ref_df.rename(columns={'d_vid': 'ori_vid', 'frame_cnt': 'ori_frame_cnt'}),
        on='ori_vid',
        how='left'
    )
    
    df['ori_vid'] = df['ori_vid'].astype(str)
    
    df['vid'] = df.apply(
        lambda x: label2id.get(x['source'], '') + x['d_vid'], 
        axis=1)
    
    return df

def filter_metadata(meta_df, json_data):
    vid_list = []
    
    for item in json_data:
        source, vid = item.split("/") 
        
        prefix_vid = label2id.get(source, '') + vid
        vid_list.append(prefix_vid)
    
    return meta_df[meta_df['vid'].isin(vid_list)].reset_index(drop=True)
    

def split_metadata(meta_df: pd.DataFrame, root_dir: str):
    """
    Splits the metadata into train and test sets based on JSON split files.
    
    Args:
        meta_df: The DataFrame returned by generate_metadata()
    Returns:
        train_meta, test_meta: Filtered DataFrames
    """
    
    train_json_path = base_dir / "train.json"
    test_json_path = base_dir / "test.json"
    
    with open(train_json_path, "r") as f:
        train_json = json.load(f)
        
    with open(test_json_path, "r") as f:
        test_json = json.load(f)
    
    train_meta = filter_metadata(meta_df, train_json)
    test_meta = filter_metadata(meta_df, test_json)
    
    train_meta.to_csv(os.path.join(root_dir, "train_metadata.csv"), index=False)
    test_meta.to_csv(os.path.join(root_dir, "test_metadata.csv"), index=False)
    
    return train_meta, test_meta

# Official FF++ source/target pair split (K-2). A manipulated video is made from
# two originals, so both must fall in the same split.
SPLITS = ("train", "val", "test")
META_COLS = [
    "label",
    "frame_cnt",
    "d_vid",
    "source",
    "ori_vid",
    "ori_frame_cnt",
    "vid",
]

# Values from the instruction document. Used for checking only.
EXPECTED = {
    "rows": 6000,
    "train_pairs": 360,
    "val_pairs": 70,
    "test_pairs": 70,
    "train_real": 720,
    "val_real": 140,
    "test_real": 140,
    "train_fake": 3600,
    "val_fake": 700,
    "test_fake": 700,
    "train_total": 4320,
    "val_total": 840,
    "test_total": 840,
    "train_crop_needed": 858,
    "val_crop_needed": 192,
    "test_per_fake_type": "140,140,140,140,140",
    "test_units": 69,
    "videos_in_68": 816,
    "units_in_68": 67,
    "test_also_in_old_test": 174,
}
EXPECTED_OVERLAPS = {
    ("train", "test"): {frozenset(p) for p in [("756", "755"), ("954", "955")]},
    ("train", "val"): {
        frozenset(p)
        for p in [
            ("605", "606"),
            ("639", "640"),
            ("838", "837"),
            ("876", "875"),
            ("983", "982"),
        ]
    },
}


def origin_ids(vid, source):
    """Original video numbers in a vid: "011", or "0_011_805" (type_target_source)."""
    parts = vid.split("_")
    ids = parts if source == "original" else parts[1:]
    count = 1 if source == "original" else 2
    if len(ids) != count or not all(len(i) == 3 and i.isdigit() for i in ids):
        raise ValueError(f"unexpected vid {vid!r} for source {source!r}")
    return ids


def youtube_name(conversion, origin):
    # "<youtube name> <number>"; the name itself may contain "_".
    return conversion[origin].rsplit(" ", 1)[0]


def split_of_origins(splits):
    split_of = {}
    for split in SPLITS:
        for pair in splits[split]:
            for origin in pair:
                if origin in split_of:
                    raise ValueError(f"origin {origin} appears twice in the splits")
                split_of[origin] = split
    return split_of


def unit_of_origins(splits, conversion):
    """One unit per pair; pairs in the same split sharing a YouTube video merge."""
    unit_of = {}
    for split in SPLITS:
        groups = []  # [origin ids, youtube names]
        for pair in splits[split]:
            ids = set(pair)
            names = {youtube_name(conversion, i) for i in pair}
            for group in [g for g in groups if g[1] & names]:
                ids |= group[0]
                names |= group[1]
                groups.remove(group)
            groups.append([ids, names])
        for ids, _ in groups:
            for origin in ids:
                unit_of[origin] = f"{split}_{min(ids)}"
    return unit_of


def youtube_overlaps(splits, conversion):
    """Origin pairs from different splits cut from the same YouTube video."""
    overlaps = {}
    for first, second in combinations(SPLITS, 2):
        found = {
            (a, b)
            for pair_a in splits[first]
            for a in pair_a
            for pair_b in splits[second]
            for b in pair_b
            if youtube_name(conversion, a) == youtube_name(conversion, b)
        }
        if found:
            overlaps[(first, second)] = found
    return overlaps


def assign_official_split(meta, splits, conversion):
    """Add the split, unit and in_68 columns."""
    split_of = split_of_origins(splits)
    unit_of = unit_of_origins(splits, conversion)
    official_pairs = {frozenset(p) for s in SPLITS for p in splits[s]}
    in_train = {youtube_name(conversion, i) for p in splits["train"] for i in p}
    leaked_pairs = [
        p
        for p in splits["test"]
        if any(youtube_name(conversion, i) in in_train for i in p)
    ]
    leaked = {i for p in leaked_pairs for i in p}

    rows = []
    for vid, source in zip(meta["vid"], meta["source"]):
        ids = origin_ids(vid, source)
        if any(i not in split_of for i in ids):
            raise ValueError(f"{vid}: origin not in the official splits")
        if len(ids) == 2 and frozenset(ids) not in official_pairs:
            raise ValueError(f"{vid}: originals are not an official pair")
        split = split_of[ids[0]]
        in_68 = split == "test" and not leaked.intersection(ids)
        rows.append((split, unit_of[ids[0]], in_68))

    out = meta.copy()
    out[["split", "unit", "in_68"]] = pd.DataFrame(rows, index=meta.index)
    return out


def check_values(manifest, old_test_vids, splits):
    fake = manifest["source"] != "original"
    actual = {"rows": len(manifest)}
    for split in SPLITS:
        rows = manifest["split"] == split
        actual[f"{split}_pairs"] = len(splits[split])
        actual[f"{split}_real"] = int((rows & ~fake).sum())
        actual[f"{split}_fake"] = int((rows & fake).sum())
        actual[f"{split}_total"] = int(rows.sum())

    was_test = manifest["vid"].isin(old_test_vids)
    test = manifest[manifest["split"] == "test"]
    in_68 = test[test["in_68"]]
    per_type = test["source"].value_counts()
    actual["train_crop_needed"] = int((was_test & (manifest["split"] == "train")).sum())
    actual["val_crop_needed"] = int((was_test & (manifest["split"] == "val")).sum())
    actual["test_per_fake_type"] = ",".join(
        str(per_type.get(s, 0)) for s in label2id
    )
    actual["test_units"] = test["unit"].nunique()
    actual["videos_in_68"] = len(in_68)
    actual["units_in_68"] = in_68["unit"].nunique()
    actual["test_also_in_old_test"] = int(test["vid"].isin(old_test_vids).sum())
    return actual


def read_meta(path):
    meta = pd.read_csv(path, dtype=str)
    if sorted(meta.columns) != sorted(META_COLS):
        raise ValueError(f"{path}: unexpected columns {list(meta.columns)}")
    if meta.isna().any().any():
        raise ValueError(f"{path}: empty values")
    return meta


def format_overlaps(overlaps):
    return "; ".join(
        f"{a}-{b}:" + " ".join(sorted("-".join(sorted(p)) for p in pairs))
        for (a, b), pairs in sorted(overlaps.items())
    )


def run_official_split(ff_repo: Path, old_meta: Path, out: Path):
    """Official FF++ pair split (K-2): check the values, then write the files."""
    dataset = ff_repo / "dataset"
    splits = {
        s: json.loads((dataset / "splits" / f"{s}.json").read_text()) for s in SPLITS
    }
    conversion = json.loads((dataset / "conversion_dict.json").read_text())

    old_train = read_meta(old_meta / "FFPP_train_metadata.csv")
    old_test = read_meta(old_meta / "FFPP_test_metadata.csv")
    meta = pd.concat([old_train, old_test[old_train.columns]], ignore_index=True)
    if meta["vid"].duplicated().any():
        raise ValueError("duplicated vid in the old metadata")

    manifest = assign_official_split(meta, splits, conversion)
    if len(manifest) != len(meta):
        raise ValueError("row count changed")

    actual = check_values(manifest, set(old_test["vid"]), splits)
    overlaps = {
        key: {frozenset(p) for p in pairs}
        for key, pairs in youtube_overlaps(splits, conversion).items()
    }
    report = [(name, value, actual[name]) for name, value in EXPECTED.items()]
    report.append(
        (
            "youtube_overlaps",
            format_overlaps(EXPECTED_OVERLAPS),
            format_overlaps(overlaps),
        )
    )
    report = pd.DataFrame(report, columns=["check", "expected", "actual"])
    report["ok"] = report["expected"].astype(str) == report["actual"].astype(str)
    print(report.to_string(index=False))
    if not report["ok"].all():
        raise SystemExit("K-2 check failed; no file was written")

    split_dir = out / "split"
    crop_dir = out / "crop_new"
    outputs = {
        split_dir / "split_manifest.csv": manifest,
        split_dir / "test_metadata.csv": manifest.loc[
            manifest["split"] == "test", meta.columns
        ],
        crop_dir / "train_metadata.csv": manifest.loc[
            manifest["vid"].isin(old_test["vid"]) & (manifest["split"] != "test"),
            meta.columns,
        ],
        split_dir / "k2_check.csv": report,
    }
    existing = [str(p) for p in outputs if p.exists()]
    if existing:
        raise SystemExit(f"refusing to overwrite: {existing}")
    for path, frame in outputs.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        frame.to_csv(path, index=False, mode="x")
        print(f"wrote {path} ({len(frame)} rows)")


# Merge the existing and the new face crops for training (K-3).
OLD_FRAME_ROWS = 94550
OLD_MISSING = 12  # videos without crops before the re-split (originals 096, 918)
MAX_NEW_MISSING = 10


def run_merge_crops(root: Path, exp: Path):
    """root holds crops/ and landmarks/ of both lists; test rows are dropped."""
    read = lambda path: pd.read_csv(path, dtype=str)
    old = read(exp / "old_meta" / "FFPP_train_frame_metadata.csv")
    new = read(exp / "crop_new" / "train_frame_metadata.csv")
    moved = read(exp / "crop_new" / "train_metadata.csv")
    manifest = read(exp / "split" / "split_manifest.csv")

    frames = pd.concat([old, new[old.columns]], ignore_index=True)
    frames["split"] = frames["vid"].map(manifest.set_index("vid")["split"])
    if frames.isna().any().any():
        raise ValueError("empty values or a vid that is not in the split manifest")
    merged = frames[frames["split"] != "test"]

    train_val = manifest[manifest["split"] != "test"]
    missing = train_val[~train_val["vid"].isin(merged["vid"])]
    is_new = missing["vid"].isin(moved["vid"])
    old_missing, new_missing = missing[~is_new], missing[is_new]
    files_missing = sum(
        not (root / "crops" / vid / f"{idx}.png").is_file()
        or not (root / "landmarks" / vid / f"{idx}.npy").is_file()
        for vid, idx in zip(merged["vid"], merged["frame_idx"])
    )
    videos = merged.drop_duplicates("vid")["split"].value_counts()
    old_missing_expected = old_missing["split"].eq("train") & old_missing[
        "vid"
    ].str.contains("096|918")

    report = [
        ("old_rows", OLD_FRAME_ROWS, len(old), len(old) == OLD_FRAME_ROWS),
        ("vid_in_both_lists", 0, len(set(old["vid"]) & set(new["vid"]))),
        ("duplicated_frames", 0, int(frames.duplicated(["vid", "frame_idx"]).sum())),
        ("splits", "train,val", ",".join(sorted(merged["split"].unique()))),
        ("old_missing_videos", OLD_MISSING, len(old_missing)),
        ("old_missing_train_096_918", OLD_MISSING, int(old_missing_expected.sum())),
        (
            "new_missing_videos",
            f"<={MAX_NEW_MISSING}",
            len(new_missing),
            len(new_missing) <= MAX_NEW_MISSING,
        ),
        ("rows_without_files", 0, files_missing),
    ]
    report = [r if len(r) == 4 else (*r, r[1] == r[2]) for r in report]
    for split in ("train", "val"):
        total = EXPECTED[f"{split}_total"]
        expected = total - int((missing["split"] == split).sum())
        actual = int(videos.get(split, 0))
        report.append((f"{split}_videos", expected, actual, expected == actual))
    report = pd.DataFrame(report, columns=["check", "expected", "actual", "ok"])
    print(report.to_string(index=False))
    print(f"merged rows: {len(merged)}")
    if len(missing):
        print(missing[["vid", "split"]].to_string(index=False))
    if not report["ok"].all():
        raise SystemExit("K-3 check failed; no file was written")

    outputs = {
        root / "train_frame_metadata.csv": merged,
        exp / "ffpp_train" / "train_frame_metadata.csv": merged,
        exp / "split" / "missing_crops.csv": missing,
        exp / "split" / "k3_check.csv": report,
    }
    existing = [str(p) for p in outputs if p.exists()]
    if existing:
        raise SystemExit(f"refusing to overwrite: {existing}")
    for path, frame in outputs.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        frame.to_csv(path, index=False, mode="x")
        print(f"wrote {path} ({len(frame)} rows)")


def main():
    parser = argparse.ArgumentParser(description="Generating Train, Test MetaData")
    parser.add_argument("--root-dir", help="Root Directory with FF++")
    parser.add_argument("--ff-repo", type=Path, help="FaceForensics repo (official split)")
    parser.add_argument("--old-meta", type=Path, help="Folder with FFPP_*_metadata.csv")
    parser.add_argument("--out", type=Path, help="Output folder (exp)")
    parser.add_argument("--merge-root", type=Path, help="Folder with all crops (K-3)")
    parser.add_argument("--print-info", default=True, type=bool, help="Display MetaData")
    
    args = parser.parse_args()

    if args.merge_root:
        if not args.out:
            parser.error("--merge-root needs --out")
        run_merge_crops(args.merge_root, args.out)
        return
    if args.ff_repo:
        if not (args.old_meta and args.out):
            parser.error("--ff-repo needs --old-meta and --out")
        run_official_split(args.ff_repo, args.old_meta, args.out)
        return
    if not args.root_dir:
        parser.error("--root-dir or --ff-repo is required")
    
    meta_df = generate_metadata(args.root_dir)
    train_meta, test_meta = split_metadata(meta_df, args.root_dir)
    
    if args.print_info:
        print("\n" + "="*50)
        print("🔍 FaceForensics++ Metadata Summary")
        print("="*50)
        
        print(f"✅ Total processed videos: {len(meta_df)}")
        print(f"📂 Train set: {len(train_meta)} videos")
        print(f"📂 Test set:  {len(test_meta)} videos")
        
        print("\n📊 Distribution by Source (Train):")
        print(train_meta['source'].value_counts())
        
        print("\n📊 Distribution by Label (Train):")
        print(train_meta['label'].value_counts())
        
        print("\n📝 Sample Data (Train Set - Top 5):")
        cols_to_show = ['vid', 'label', 'source', 'frame_cnt', 'ori_vid']
        print(train_meta[cols_to_show].head())
        
        print("="*50)
        print(f"🚀 Metadata CSV files saved to: {args.root_dir}")
        print("="*50 + "\n")
    
if __name__ == "__main__":
    main()
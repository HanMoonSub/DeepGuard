"""Paired bootstrap CIs that resample groups of videos sharing an original or a person.

Inputs are the per-video score files of the earlier experiments. They are not in this repository.

Usage:
  python experiments/stats/group_bootstrap.py ffpp --scores "DIR/*.csv" --subsets FFPP_subset_manifest.csv --out OUT.csv
  python experiments/stats/group_bootstrap.py kodf --scores "DIR/*.csv" --out OUT.csv
"""

import argparse
import glob
import re

import numpy as np
import pandas as pd

SEEDS = (2025, 2026, 2027)
N_RESAMPLES = 2000
BOOTSTRAP_SEED = 2718
CHUNK = 50
FFPP_PAIRS = [
    ("full", "high"),
    ("full", "rawlow"),
    ("full", "parammatch"),
    ("full", "simplefusion"),
    ("rawlow", "high"),
    ("rawlow", "simplefusion"),
    ("simplefusion", "backbone"),
    ("high", "backbone"),
]
KODF_PAIRS = [("full", "high")]


def connected_groups(targets, sources):
    """Videos linked through any shared target or source get the same group."""
    parent = {}

    def root(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            x = parent[x]
        return x

    for target, source in zip(targets, sources):
        root(target)
        if isinstance(source, str):
            parent[root(target)] = root(source)
    return np.array([root(t) for t in targets])


def metrics(score, label, weight):
    """Returns the metrics for each row of `weight` (resamples x videos)."""
    pos, neg = weight * (label == 1), weight * (label == 0)
    n_pos, n_neg = pos.sum(1), neg.sum(1)
    fake = score >= 0.5
    tpr = pos[:, fake].sum(1) / n_pos
    tnr = neg[:, ~fake].sum(1) / n_neg

    # AUROC from weighted counts at each distinct score, ties count as half
    values, index = np.unique(score, return_inverse=True)
    order = np.argsort(index, kind="stable")
    starts = np.searchsorted(index[order], np.arange(len(values)))
    pos_at = np.add.reduceat(pos[:, order], starts, axis=1)
    neg_at = np.add.reduceat(neg[:, order], starts, axis=1)
    auroc = (pos_at * (np.cumsum(neg_at, 1) - neg_at / 2)).sum(1) / n_pos / n_neg

    p = np.clip(score, 1e-15, 1 - 1e-15)
    loss = -(label * np.log(p) + (1 - label) * np.log(1 - p))
    return {
        "AUROC": auroc,
        "Accuracy_pp": 100 * (tpr * n_pos + tnr * n_neg) / (n_pos + n_neg),
        "BA_pp": 50 * (tpr + tnr),
        "LogLoss": (weight @ loss) / weight.sum(1),
    }


def paired_cis(scores, label, group, pairs):
    """Every seed and pair reuses the same resamples. One-class resamples are dropped."""
    group = np.unique(group, return_inverse=True)[1]
    n_groups = group.max() + 1
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    counts = np.stack([
        np.bincount(rng.integers(0, n_groups, n_groups), minlength=n_groups) for _ in range(N_RESAMPLES)
    ])
    real = np.bincount(group, label == 0, n_groups)
    fake = np.bincount(group, label == 1, n_groups)
    counts = counts[(counts @ real > 0) & (counts @ fake > 0)]

    point = {k: metrics(s, label, np.ones((1, len(label)))) for k, s in scores.items()}
    draws = {}
    for k, s in scores.items():
        parts = [
            metrics(s, label, counts[i : i + CHUNK][:, group].astype(float)) for i in range(0, len(counts), CHUNK)
        ]
        draws[k] = {m: np.concatenate([p[m] for p in parts]) for m in parts[0]}

    rows = []
    for first, second in pairs:
        for seed in SEEDS:
            a, b = (first, seed), (second, seed)
            for m in point[a]:
                low, high = np.percentile(draws[a][m] - draws[b][m], [2.5, 97.5])
                rows.append({
                    "first": first,
                    "second": second,
                    "seed": seed,
                    "metric": m,
                    "diff": point[a][m][0] - point[b][m][0],
                    "ci95_lo": low,
                    "ci95_hi": high,
                    "n_groups": n_groups,
                    "n_valid": len(counts),
                })
    return rows


def load_scores(pattern, runs):
    """Returns the shared video table and {(structure, seed): scores}, checked to cover the same videos."""
    tables = {}
    for path in sorted(glob.glob(pattern)):
        match = re.search(r"_b[05]_([a-z]+)_(\d{4})", path)
        key = (match[1], int(match[2]))
        if key in tables:
            raise ValueError(f"two score files for {key}")
        table = pd.read_csv(path, dtype={"vid": str, "pid": str, "ori_vid": str})
        tables[key] = table.sort_values("vid").reset_index(drop=True)
    missing = [(name, seed) for name in runs for seed in SEEDS if (name, seed) not in tables]
    if missing:
        raise ValueError(f"missing score files: {missing}")
    base = next(iter(tables.values()))
    for key, table in tables.items():
        if not table[["vid", "label"]].equals(base[["vid", "label"]]):
            raise ValueError(f"{key} does not cover the same videos")
    return base, {k: t.score.to_numpy() for k, t in tables.items()}


def ffpp(args):
    base, scores = load_scores(args.scores, {name for pair in FFPP_PAIRS for name in pair})
    keys = [f"{s}/{v if s == 'original' else v[2:]}" for s, v in zip(base.source, base.vid)]
    subsets = pd.read_csv(args.subsets, dtype={"target_id": str, "source_id": str}, encoding="utf-8-sig")
    subsets = subsets.set_index("video_key").loc[keys]
    # Groups come from the whole test set and are kept for the subset
    group = connected_groups(subsets.target_id, subsets.source_id)
    label = base.label.to_numpy()

    rows = []
    for name, keep in (("S0", np.ones(len(label), bool)), ("S3", subsets.S3.to_numpy(bool))):
        part = {k: s[keep] for k, s in scores.items()}
        rows += [{"subset": name, **row} for row in paired_cis(part, label[keep], group[keep], FFPP_PAIRS)]
    return rows


def kodf(args):
    base, scores = load_scores(args.scores, {"full", "high"})
    # KoDF fake names are {target person}_{source person}_...
    source = base.vid.str.split("_").str[1].where(base.source != "original", None)
    label = base.label.to_numpy()
    rows = []
    for unit, group in (("pid", base.pid.to_numpy()), ("component", connected_groups(base.pid, source))):
        rows += [{"resample_unit": unit, **row} for row in paired_cis(scores, label, group, KODF_PAIRS)]
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dataset", choices=("ffpp", "kodf"))
    parser.add_argument("--scores", required=True, help="glob of per-video score files")
    parser.add_argument("--subsets", help="subset manifest (ffpp only)")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    if args.dataset == "ffpp" and not args.subsets:
        parser.error("ffpp needs --subsets")

    result = pd.DataFrame(ffpp(args) if args.dataset == "ffpp" else kodf(args))
    result.to_csv(args.out, index=False)
    print(f"{len(result)} rows -> {args.out}")


if __name__ == "__main__":
    main()

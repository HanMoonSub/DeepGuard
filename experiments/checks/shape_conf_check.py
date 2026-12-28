"""Traces module shapes, audits the head and tests the conf aggregation boundaries.

Usage: python experiments/checks/shape_conf_check.py OUT_DIR
"""

import csv
import json
import sys
from pathlib import Path

import numpy as np
import timm
import torch
import yaml

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

# Only shapes are checked, so the ImageNet weights are not needed
_create_model = timm.create_model
timm.create_model = lambda name, *a, **k: _create_model(name, *a, **{**k, "pretrained": False})

from deepguard.models.ms_eff_gcvit import MultiScaleEffGCViT
from inference.video_predictor import VideoPredictor

CONFIGS = [
    "ms_eff_gcvit_b0/ff++",
    "high_eff_gcvit_b0/ff++",
    "raw_low_eff_gcvit_b0/ff++",
    "param_match_high_eff_gcvit_b0/ff++",
    "simple_fusion_eff_gcvit_b0/ff++",
    "eff_b0/ff++",
    "ms_eff_gcvit_b5/kodf",
    "high_eff_gcvit_b5/kodf",
]


def shapes(value):
    if torch.is_tensor(value):
        return list(value.shape)
    if isinstance(value, (list, tuple)):
        return [shapes(v) for v in value]
    return type(value).__name__


def is_traced(name, module):
    parts = name.split(".")
    if name and len(parts) <= 3 and not parts[-1].isdigit():
        return True
    return type(module).__name__ in ("GCViTBlock", "GCViTLayer", "Linear") and "head" in name


def trace_model(config):
    cfg = yaml.safe_load((REPO / "deepguard" / "config" / f"{config}.yaml").read_text())["model"]
    model = MultiScaleEffGCViT(**cfg).eval()
    trace = []
    for name, module in model.named_modules():
        if is_traced(name, module):
            module.register_forward_hook(
                lambda mod, i, o, name=name: trace.append([name, type(mod).__name__, shapes(i), shapes(o)])
            )
    with torch.no_grad():
        output = model(torch.zeros(1, 3, *cfg["img_size"]))
    return {
        "input": cfg["img_size"],
        "output": list(output.shape),
        "params": sum(p.numel() for p in model.parameters()),
        "trainable": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "gcvit_blocks": sum(type(m).__name__ == "GCViTBlock" for m in model.modules()),
        "head": [[n, str(m)] for n, m in model.named_modules() if "head" in n and not list(m.children())],
        "trace": trace,
    }


def conf_cases():
    """Returns [case, n_valid, n_fake_gt_0.8, n_low_lt_0.2, result, pass] rows."""

    def aggregate(probs):
        return float(VideoPredictor._frame_aggregate(None, np.array(probs, float), "conf"))

    rows = []

    def check(case, n, n_fake, n_low, expected):
        probs = [0.9] * n_fake + [0.05] * n_low + [0.5] * (n - n_fake - n_low)
        result = aggregate(probs)
        target = np.mean(probs) if expected is None else expected
        rows.append([case, n, n_fake, n_low, round(result, 6), bool(abs(result - target) < 1e-9)])

    for n, below, above in ((20, 8, 9), (19, 7, 8)):
        check("fake>0.8 경계 아래: 전체 평균", n, below, 0, None)
        check("fake>0.8 경계 위: 상위 평균", n, above, 0, 0.9)
    for n, below, above in ((20, 18, 19), (19, 17, 18)):
        check("real<0.2 경계 아래: 전체 평균", n, 0, below, None)
        check("real<0.2 경계 위: 하위 평균", n, 0, above, 0.05)
    check("n=1 fake", 1, 1, 0, 0.9)
    check("n=1 real", 1, 0, 1, 0.05)
    for value in (0.8, 0.2):
        result = aggregate([value] * 20)
        case = f"20장 모두 정확히 {value}: 엄격 부등호라 전체 평균"
        rows.append([case, 20, 0, 0, round(result, 6), abs(result - value) < 1e-9])

    no_face = VideoPredictor.__new__(VideoPredictor)
    no_face._get_predict = lambda *a: np.array([])
    score = no_face.predict_video("none")
    rows.append(["n=0 (얼굴 없음)", 0, 0, 0, score, score == 0.5])

    index = [int(i) for i in VideoPredictor._get_frame_indices(None, 300, 20)]
    ok = len(index) == 20 and index[0] == 0 and index[-1] == 299
    rows.append(["프레임 index (300프레임)", 20, 0, 0, str(index), ok])
    return rows


def main():
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)

    models = {config.split("/")[0]: trace_model(config) for config in CONFIGS}
    for name, info in models.items():
        print(name, info["params"], info["trainable"], info["gcvit_blocks"])
    (out / "shape_trace.json").write_text(json.dumps(models, indent=1, ensure_ascii=False))

    rows = conf_cases()
    with open(out / "conf_boundary_test.csv", "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["case", "n_valid", "n_fake_gt_0.8", "n_low_lt_0.2", "result", "pass"])
        writer.writerows(rows)
    failed = [row for row in rows if not row[-1]]
    print(f"conf cases: {len(rows)}, failed: {len(failed)}")
    if failed:
        raise SystemExit(f"failed: {failed}")


if __name__ == "__main__":
    main()

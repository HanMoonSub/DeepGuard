import types

import pandas as pd
import pytest
import torch

import run_queue
from deepguard.data import select_originals
from deepguard.scheduler import fetch_scheduler
from deepguard.utils.runs import (
    NAN_FILE,
    append_epoch,
    count_epochs,
    run_name,
    stop_if_not_finite,
)


def write_epochs(run_dir, n):
    run_dir.mkdir(parents=True, exist_ok=True)
    for epoch in range(1, n + 1):
        append_epoch(run_dir, epoch=epoch, train_loss=0.1, valid_loss=0.1, valid_auc=0.9, order_sha256="x")


@pytest.fixture
def trained(monkeypatch):
    """Replaces the training command; returns the names it was started with."""
    names = []

    def fake_run(command, check):
        arg = lambda flag: command[command.index(flag) + 1]
        name = run_name(
            arg("--model-ver"), float(arg("--l-block-lr")), float(arg("--h-block-lr")), arg("--seed")
        )
        names.append(name)
        if name in fake_run.failing:
            return types.SimpleNamespace(returncode=1)
        write_epochs(run_queue.Path(arg("--runs-dir")) / name, int(arg("--epochs")))
        return types.SimpleNamespace(returncode=0)

    fake_run.failing = set()
    monkeypatch.setattr(run_queue.subprocess, "run", fake_run)
    return types.SimpleNamespace(names=names, failing=fake_run.failing)


def test_run_name():
    assert run_name("ms_eff_gcvit_b0", 2e-4, 4e-4, 2025) == "full_L1_2025"
    with pytest.raises(ValueError):
        run_name("ms_eff_gcvit_b0", 3e-4, 4e-4, 2025)
    with pytest.raises(ValueError):
        run_name("low_eff_gcvit_b0", 2e-4, 4e-4, 2025)


def test_planned_runs():
    assert len(run_queue.planned_runs("smoke")) == 8
    assert len(run_queue.planned_runs("L")) == 6
    stage_m = run_queue.planned_runs("M", "L1")
    assert len(set(stage_m)) == 18
    assert len(set(stage_m) - set(run_queue.planned_runs("L"))) == 16


def test_queue_skips_complete_and_restarts_interrupted(tmp_path, trained):
    write_epochs(tmp_path / "full_L0_2025", 20)
    write_epochs(tmp_path / "full_L0_2026", 7)
    write_epochs(tmp_path / "full_L0_2026_interrupted1", 3)
    run_queue.run_queue(["full_L0_2025", "full_L0_2026", "full_L1_2025"], "data", tmp_path, 20)
    assert trained.names == ["full_L0_2026", "full_L1_2025"]
    assert count_epochs(tmp_path / "full_L0_2026") == 20
    assert count_epochs(tmp_path / "full_L0_2026_interrupted1") == 3
    assert count_epochs(tmp_path / "full_L0_2026_interrupted2") == 7


def test_queue_stops_at_the_first_failure(tmp_path, trained):
    trained.failing.add("full_L0_2026")
    with pytest.raises(SystemExit):
        run_queue.run_queue(["full_L0_2025", "full_L0_2026", "full_L1_2025"], "data", tmp_path, 20)
    assert trained.names == ["full_L0_2025", "full_L0_2026"]


def test_queue_waits_until_a_nan_folder_is_renamed(tmp_path, trained):
    # also blocks when the stopped run is not in the current list
    run_dir = tmp_path / "high_L1_2027"
    run_dir.mkdir()
    with pytest.raises(FloatingPointError):
        stop_if_not_finite(run_dir, 3, "train_loss", float("nan"))
    with pytest.raises(SystemExit):
        run_queue.run_queue(["full_L0_2025"], "data", tmp_path, 20)
    assert trained.names == []
    run_dir.rename(tmp_path / "high_L1_2027_nan1")
    run_queue.run_queue(["full_L0_2025"], "data", tmp_path, 20)
    assert trained.names == ["full_L0_2025"]
    assert (tmp_path / "high_L1_2027_nan1" / NAN_FILE).exists()


def test_scheduler_reaches_its_minimum_at_epoch_20():
    cfg = types.SimpleNamespace(train=types.SimpleNamespace(scheduler="CosineAnnealingLR", epochs=20))
    optimizer = torch.optim.AdamW([torch.nn.Parameter(torch.zeros(1))], lr=1.0)
    scheduler = fetch_scheduler(optimizer, cfg)
    lrs = []
    for _ in range(20):
        lrs.append(optimizer.param_groups[0]["lr"])
        optimizer.step()
        scheduler.step()
    assert min(lrs) == lrs[-1] == pytest.approx(0.007, abs=0.0005)


def test_select_originals():
    def pair(a, b, split):
        fakes = [f"{t}_{x}_{y}" for t in range(5) for x, y in ((a, b), (b, a))]
        return [(vid, split) for vid in (a, b, *fakes)]

    rows = pair("011", "805", "train") + pair("020", "344", "train") + pair("033", "097", "val")
    meta = pd.DataFrame(rows, columns=["vid", "split"])
    chosen = select_originals(meta, ["011", "805", "033", "097"])
    assert chosen["vid"].nunique() == 24
    with pytest.raises(ValueError):  # partner missing
        select_originals(meta, ["011", "020", "033", "097"])
    with pytest.raises(ValueError):  # no crops for one video
        select_originals(meta[meta["vid"] != "0_011_805"], ["011", "805", "033", "097"])

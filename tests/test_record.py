import os
import subprocess
import sys

import pytest
import torch

from deepguard.utils.record import (
    code_sha256,
    git_state,
    optimizer_record,
    tensor_sha256,
)


def make_code(root):
    (root / "deepguard" / "config").mkdir(parents=True)
    (root / "train_eff_gcvit.py").write_text("train")
    (root / "deepguard" / "a.py").write_text("a")
    (root / "deepguard" / "config" / "b.yaml").write_text("lr: 1")
    (root / "deepguard" / "notes.txt").write_text("x")


def test_code_sha256_covers_py_and_yaml_only(tmp_path):
    make_code(tmp_path)
    before = code_sha256(tmp_path)
    (tmp_path / "deepguard" / "notes.txt").write_text("y")
    (tmp_path / "run_queue.py").write_text("y")
    assert code_sha256(tmp_path) == before
    (tmp_path / "deepguard" / "config" / "b.yaml").write_text("lr: 2")
    assert code_sha256(tmp_path) != before


def test_git_state_reports_uncommitted_code(tmp_path):
    assert git_state(tmp_path)["commit"] is None
    make_code(tmp_path)
    git = ["git", "-C", str(tmp_path), "-c", "user.name=t", "-c", "user.email=t@example.com"]
    subprocess.run([*git, "init", "-q"], check=True)
    subprocess.run([*git, "add", "."], check=True)
    subprocess.run([*git, "-c", "core.hooksPath=/dev/null", "commit", "-qm", "x"], check=True)
    state = git_state(tmp_path)
    assert len(state["commit"]) == 40 and state["uncommitted_changes"] is False
    (tmp_path / "deepguard" / "a.py").write_text("changed")
    assert git_state(tmp_path)["uncommitted_changes"] is True


def test_tensor_sha256_depends_on_values():
    x = torch.arange(6.0).view(2, 3)
    assert tensor_sha256(x) == tensor_sha256(x.clone())
    assert tensor_sha256(x) != tensor_sha256(x + 1)


def test_optimizer_record_rejects_a_missing_layer():
    model = torch.nn.Sequential(torch.nn.Linear(3, 2), torch.nn.Linear(2, 1))
    groups = [{"params": list(m.parameters()), "name": n} for n, m in zip(("backbone", "head"), model)]
    record = optimizer_record(model, torch.optim.AdamW(groups, lr=0.1))
    assert record["optimizer_parameters"] == record["trainable_parameters"] == 11
    assert record["learning_rates"] == {"backbone": 0.1, "head": 0.1}
    with pytest.raises(ValueError):
        optimizer_record(model, torch.optim.AdamW(groups[:1], lr=0.1))


def test_console_log_keeps_output_and_traceback_without_the_key(tmp_path):
    script = (
        "import sys; from deepguard.utils.record import start_console_log\n"
        f"start_console_log({str(tmp_path)!r})\n"
        "print('hello secret-key'); print('bar', file=sys.stderr); raise RuntimeError('boom')"
    )
    env = {**os.environ, "WANDB_API_KEY": "secret-key"}
    result = subprocess.run([sys.executable, "-c", script], env=env, capture_output=True, text=True, check=False)
    log = (tmp_path / "console.log").read_text()
    assert result.returncode == 1 and "hello" in result.stdout
    assert "hello ***" in log and "bar" in log and "RuntimeError: boom" in log
    assert "secret-key" not in log

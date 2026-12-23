import pytest
import torch
from omegaconf import OmegaConf

from deepguard.models.ms_eff_gcvit import MultiScaleEffGCViT
from deepguard.optimizer.build_optimizer import build_ms_eff_gcvit_optimizer

CONFIG = "deepguard/config/ms_eff_gcvit_film_h_b0/ff++.yaml"


def build(**overrides):
    cfg = OmegaConf.load(CONFIG)
    model = MultiScaleEffGCViT(**{**cfg.model, **overrides})
    return model, cfg


def head_input(model, x):
    seen = {}
    hook = model.head.register_forward_pre_hook(lambda _, args: seen.update(z=args[0]))
    model(x)
    hook.remove()
    return seen["z"]


def test_starts_as_the_unmodulated_high_vector():
    model, _ = build()
    model.eval()
    x = torch.randn(2, 3, 224, 224)
    with torch.no_grad():
        feat = model.feat_extractor(x)
        z_h = model.h_gcvit(feat[model.h_meta["feature_idx"]])
        z = head_input(model, x)
    torch.testing.assert_close(z, z_h)


def test_modulation_is_residual_and_conditioned_on_low():
    model, _ = build()
    model.eval()
    torch.nn.init.normal_(model.film.weight, std=0.02)
    torch.nn.init.normal_(model.film.bias, std=0.02)
    x = torch.randn(2, 3, 224, 224)
    with torch.no_grad():
        feat = model.feat_extractor(x)
        z_l = model.l_gcvit(feat[model.l_meta["feature_idx"]])
        z_h = model.h_gcvit(feat[model.h_meta["feature_idx"]])
        gamma, beta = model.film(z_l).chunk(2, dim=-1)
        z = head_input(model, x)
    torch.testing.assert_close(z, z_h + gamma * z_h + beta)


def test_film_parameters_are_trained_with_head_settings():
    model, cfg = build()
    optimizer = build_ms_eff_gcvit_optimizer(model, cfg)
    lr_of = {id(p): g["lr"] for g in optimizer.param_groups for p in g["params"]}
    assert lr_of[id(model.film.weight)] == cfg.train.head_lr
    assert lr_of[id(model.film.bias)] == cfg.train.head_lr
    assert len(lr_of) == len(list(model.parameters()))


def test_sizes():
    model, _ = build()
    assert model.head[1].in_features == 256
    assert sum(p.numel() for p in model.parameters()) == 8_730_379


@pytest.mark.parametrize(
    "overrides", [{"fusion": "nope"}, {"use_low": False}, {"use_low_gcvit": False}]
)
def test_invalid_fusion_settings_are_rejected(overrides):
    with pytest.raises(ValueError):
        build(**overrides)

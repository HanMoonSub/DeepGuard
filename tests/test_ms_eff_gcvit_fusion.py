import pytest
import torch
from omegaconf import OmegaConf

from deepguard.layers.transformer import CrossAttnFusion
from deepguard.models.ms_eff_gcvit import MultiScaleEffGCViT

CFG = "deepguard/config/ms_eff_gcvit_b0/ff++.yaml"


def build(**over):
    cfg = OmegaConf.to_container(OmegaConf.load(CFG).model)
    cfg.update(over)
    return MultiScaleEffGCViT(**cfg).eval()


def n_params(m):
    return sum(p.numel() for p in m.parameters())


def test_concat_default_unchanged():
    m = build()
    assert n_params(m) == 8_699_723
    assert not any(k.startswith("fusion.") for k in m.state_dict())
    assert m.head[0].normalized_shape == (448,)
    x = torch.randn(2, 3, 224, 224)
    with torch.no_grad():
        feat = m.feat_extractor(x)
        expected = m.head(torch.cat([
            m.l_gcvit(feat[m.l_meta["feature_idx"]]),
            m.h_gcvit(feat[m.h_meta["feature_idx"]]),
        ], dim=-1))
        assert torch.allclose(m(x), expected, atol=1e-5)


@pytest.mark.parametrize("fusion,head_in,q_dim,kv_dim", [("cross_h", 256, 256, 192), ("cross_l", 192, 192, 256)])
def test_cross_shapes(fusion, head_in, q_dim, kv_dim):
    m = build(fusion=fusion)
    assert m.head[0].normalized_shape == (head_in,)
    assert isinstance(m.fusion, CrossAttnFusion)
    assert m.fusion.norm_q.normalized_shape == (q_dim,)
    assert m.fusion.norm_kv.normalized_shape == (kv_dim,)
    with torch.no_grad():
        assert m(torch.randn(2, 3, 224, 224)).shape == (2, 1)


@pytest.mark.parametrize("over", [{"fusion": "bad"}, {"fusion": "cross_h", "use_low": False},
                                  {"fusion": "cross_l", "use_high": False},
                                  {"fusion": "cross_h", "use_low_gcvit": False}])
def test_invalid_fusion_raises(over):
    with pytest.raises(ValueError):
        build(**over)


def test_batch1_and_bf16():
    m = build(fusion="cross_h")
    with torch.no_grad():
        assert m(torch.randn(1, 3, 224, 224)).shape == (1, 1)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            out = m(torch.randn(2, 3, 224, 224))
    assert out.shape == (2, 1) and torch.isfinite(out.float()).all()


@pytest.mark.parametrize("fusion", ["concat", "cross_h", "cross_l"])
def test_all_params_in_optimizer(fusion):
    from deepguard.optimizer.build_optimizer import build_ms_eff_gcvit_optimizer

    cfg = OmegaConf.load(CFG)
    m = build(fusion=fusion)
    opt = build_ms_eff_gcvit_optimizer(m, cfg)
    in_opt = {id(p) for g in opt.param_groups for p in g["params"]}
    assert in_opt == {id(p) for p in m.parameters()}
    fusion_ids = {id(p) for n, p in m.named_parameters() if n.startswith("fusion.")}
    for g in opt.param_groups:
        if any(id(p) in fusion_ids for p in g["params"]):
            assert g["name"] == "head" and g["lr"] == cfg.train.head_lr


@pytest.mark.parametrize("fusion", ["cross_h", "cross_l"])
def test_v2_configs_build(fusion):
    full = OmegaConf.load(CFG)
    cfg = OmegaConf.load(f"deepguard/config/ms_eff_gcvit_v2_{fusion[-1]}_b0/ff++.yaml")
    assert cfg.model.fusion == fusion
    model_cfg = OmegaConf.to_container(cfg.model)
    del model_cfg["fusion"]
    assert model_cfg == OmegaConf.to_container(full.model)
    assert OmegaConf.to_container(cfg.train) == OmegaConf.to_container(full.train)
    MultiScaleEffGCViT(**cfg.model)

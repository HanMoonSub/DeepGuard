import torch
from torch import nn

from deepguard.layers.transformer import CrossAttnFusion, GCViT


def _gcvit():
    return GCViT(
        in_chs=320, input_resolution=7, dim=256, depths=[4],
        window_size=[7], mlp_ratio=[4], num_heads=[4],
    ).eval()


def test_forward_tokens_matches_forward():
    m = _gcvit()
    x = torch.randn(2, 320, 7, 7)
    with torch.no_grad():
        tokens = m.forward_tokens(x)
        pooled = m(x)
    assert tokens.shape == (2, 7, 7, 256)
    assert torch.allclose(tokens.mean((1, 2)), pooled, atol=1e-5)


def test_cross_attn_shapes():
    m = CrossAttnFusion(256, 192).eval()
    out = m(torch.randn(2, 49, 256), torch.randn(2, 49, 192))
    assert out.shape == (2, 49, 256)


def test_cross_attn_has_no_dropout():
    m = CrossAttnFusion(256, 192)
    assert not any(isinstance(x, nn.Dropout) for x in m.modules())
    assert m.attn.dropout == 0

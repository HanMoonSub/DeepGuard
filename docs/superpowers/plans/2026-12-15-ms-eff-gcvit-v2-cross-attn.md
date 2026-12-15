# MS-EffGCViT v2 (cross-attention fusion) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add `fusion="cross_h"|"cross_l"` to `MultiScaleEffGCViT` (one cross-attention block between the Low and High GCViT token maps) plus configs and training entry for `ms_eff_gcvit_v2_h_b0` / `ms_eff_gcvit_v2_l_b0`.

**Architecture:** `GCViT.forward_tokens` exposes the token map before GAP; a new `CrossAttnFusion` block updates the query branch tokens using the other branch as key/value; only the query tokens are GAP'd into the Head. Default `fusion="concat"` keeps all existing models and checkpoints unchanged.

**Tech Stack:** PyTorch (`nn.MultiheadAttention`), OmegaConf configs, pytest (CPU).

**Spec:** `docs/superpowers/specs/2026-12-15-ms-eff-gcvit-v2-cross-attn-design.md`

## Global Constraints

- Work on branch `develop-a`, no worktree, no new branch. The user commits and pushes (GPG signing fails in the agent environment): each commit step only prints the recommended command.
- Code comments/docstrings in English; keep the `l_`/`h_` prefix convention. Minimal diffs, no whole-file reformatting (the ruff hook reformats; edit with targeted patches and check `git diff --stat`).
- Defaults must not change: `fusion="concat"`, existing `state_dict` keys and outputs identical (Full B0 params = 8,699,723, head input 448).
- Cross-attention block: heads 4, MLP ratio 4, **no dropout / drop_path** (user decision). Head keeps its own Dropout(0.1).
- Query-branch GAP vector only goes to the Head: `cross_h` Head input 256 (query High, kv Low 192), `cross_l` Head input 192 (query Low, kv High 256), B0.
- Run ID arms `v2h` / `v2l`; model_ver names `ms_eff_gcvit_v2_h_b0`, `ms_eff_gcvit_v2_l_b0` (B0 only; FF++ config only).
- Inference/timm registration is out of scope (done after training with `ffpp_reeval.py --config`, which builds `MultiScaleEffGCViT(**cfg.model)`).

## Review Focus

- `fusion="cross_h"` with `use_low=False` (or `use_high=False`) must raise `ValueError`, not silently run.
- Unknown `fusion` string must raise `ValueError`.
- Batch size 1 in `eval()` and a bf16 autocast forward must run and return finite `(B,1)` logits.
- Every parameter of a v2 model must be in an optimizer group (a missed `fusion.*` parameter would silently never train).
- `fusion="concat"` model must have no `fusion.*` keys and unchanged forward composition.

---

### Task 1: `GCViT.forward_tokens` and `CrossAttnFusion`

**Files:**
- Modify: `deepguard/layers/transformer.py` (class `GCViT`; add class `CrossAttnFusion` after it)
- Create: `tests/test_cross_attn_fusion.py`

**Interfaces:**
- Produces: `GCViT.forward_tokens(x: Tensor[B,in_chs,H,W]) -> Tensor[B,h,w,C]` (after `self.norm`, before avgpool); `GCViT.forward` unchanged output.
- Produces: `CrossAttnFusion(q_dim: int, kv_dim: int, num_heads: int = 4, mlp_ratio: float = 4.0)`; `forward(q: Tensor[B,Nq,q_dim], kv: Tensor[B,Nkv,kv_dim]) -> Tensor[B,Nq,q_dim]`.

- [ ] **Step 1: Write failing tests** in `tests/test_cross_attn_fusion.py`: `test_forward_tokens_matches_forward` (GCViT with `in_chs=320, input_resolution=7, dim=256, depths=[4], window_size=[7], mlp_ratio=[4], num_heads=[4]` in `eval()`: `forward_tokens(x).mean((1,2))` allclose `forward(x)`, tokens shape `(2,7,7,256)`); `test_cross_attn_shapes` (`CrossAttnFusion(256,192)` on `(2,49,256)`,`(2,49,192)` returns `(2,49,256)`); `test_cross_attn_has_no_dropout` (no `nn.Dropout` module; `nn.MultiheadAttention.dropout == 0`).
- [ ] **Step 2: Run** `.venv/Scripts/python.exe -m pytest tests/test_cross_attn_fusion.py -q` — expect FAIL (missing attribute / import).
- [ ] **Step 3: Implement.** `forward_tokens` = the existing body of `forward` up to and including `self.norm`; `forward` calls it then permute→avgpool→reshape as before. `CrossAttnFusion`: pre-norm `norm_q=LayerNorm(q_dim)`, `norm_kv=LayerNorm(kv_dim)`, `attn=nn.MultiheadAttention(q_dim, num_heads, kdim=kv_dim, vdim=kv_dim, batch_first=True)` (dropout 0), `q = q + attn(norm_q(q), norm_kv(kv), norm_kv(kv))[0]`, then `norm_mlp=LayerNorm(q_dim)`, `mlp=Sequential(Linear(q_dim, int(q_dim*mlp_ratio)), GELU, Linear(..., q_dim))`, `q = q + mlp(norm_mlp(q))`; init Linear/LayerNorm like `GCViT._init_weights` (trunc_normal std .02, zero bias, LN weight 1).
- [ ] **Step 4: Run tests** — expect 3 passed.
- [ ] **Step 5: Commit (user runs):** `git add deepguard/layers/transformer.py tests/test_cross_attn_fusion.py` / `git commit -m "✨ Add GCViT token output and cross-attention fusion block"`

### Task 2: `fusion` argument in `MultiScaleEffGCViT`

**Files:**
- Modify: `deepguard/models/ms_eff_gcvit.py`
- Test: `tests/test_ms_eff_gcvit_fusion.py`

**Interfaces:**
- Consumes: `GCViT.forward_tokens`, `CrossAttnFusion` (Task 1).
- Produces: `MultiScaleEffGCViT(..., fusion: str = "concat", fusion_heads: int = 4)`; attribute `self.fusion` module (`CrossAttnFusion` or `None`); `fusion in {"concat","cross_h","cross_l"}`.

- [ ] **Step 1: Write failing tests** (build models from `OmegaConf.load("deepguard/config/ms_eff_gcvit_b0/ff++.yaml").model` plus `fusion=`): `test_concat_default_unchanged` (params == 8,699,723; no key starting `fusion.`; `m.head[0].normalized_shape == (448,)`; `forward(x)` equals `m.head(torch.cat([m.l_gcvit(l), m.h_gcvit(h)], -1))` using `m.feat_extractor(x)` and `l_meta/h_meta["feature_idx"]`, in `eval()`); `test_cross_h_shapes` (Head input 256, `fusion` is `CrossAttnFusion` with q_dim 256/kv_dim 192, output `(2,1)`); `test_cross_l_shapes` (Head input 192, q_dim 192/kv_dim 256); `test_invalid_fusion_raises` (`fusion="bad"` and `fusion="cross_h"` with `use_low=False` both `ValueError`); `test_batch1_and_bf16` (batch 1 eval; `torch.autocast("cpu", dtype=torch.bfloat16)` forward finite, shape `(B,1)`).
- [ ] **Step 2: Run** `.venv/Scripts/python.exe -m pytest tests/test_ms_eff_gcvit_fusion.py -q` — expect FAIL (unexpected kwarg).
- [ ] **Step 3: Implement.** Validate `fusion` early (`ValueError` for unknown value, or cross mode without `use_low` and `use_high` and both GCViTs enabled, i.e. `use_low_gcvit` and `use_high_gcvit` True). For cross modes: `fusion_dim` = query branch final dim (`h_dim * 2**(len(h_depths)-1)` for `cross_h`, `l_dim * 2**(len(l_depths)-1)` for `cross_l`) instead of the sum; build `self.fusion = CrossAttnFusion(q_dim, kv_dim, fusion_heads)`; docstring entries for both args. In `forward`, cross modes call `forward_tokens` on both GCViTs, flatten `(B,h,w,C)->(B,h*w,C)`, `fusion_out = self.fusion(q, kv).mean(1)`; the concat path stays byte-identical in behavior.
- [ ] **Step 4: Run tests** — expect all passed; also rerun Task 1 tests.
- [ ] **Step 5: Commit (user runs):** `git add deepguard/models/ms_eff_gcvit.py tests/test_ms_eff_gcvit_fusion.py` / `git commit -m "✨ Add cross-attention fusion option to MultiScaleEffGCViT"`

### Task 3: Optimizer coverage for `fusion.*`

**Files:**
- Modify: `deepguard/optimizer/build_optimizer.py` (`build_ms_eff_gcvit_optimizer`: the `elif "head" in name` branch becomes `elif "head" in name or "fusion" in name`; update the docstring line listing components)
- Test: `tests/test_ms_eff_gcvit_fusion.py` (append)

**Interfaces:**
- Consumes: `MultiScaleEffGCViT(fusion=...)` (Task 2); `build_ms_eff_gcvit_optimizer(model, cfg) -> torch.optim.Optimizer` with `cfg` from `deepguard/config/ms_eff_gcvit_b0/ff++.yaml` (needs `cfg.train.*_lr/_wd`).

- [ ] **Step 1: Write failing test** `test_all_params_in_optimizer[fusion]` for `fusion in ("concat","cross_h","cross_l")`: the set of `id(p)` over all optimizer param groups equals the set over `model.parameters()`, and every `fusion.*` parameter's group has `name == "head"` with `lr == cfg.train.head_lr`.
- [ ] **Step 2: Run** — expect FAIL for cross modes (fusion params missing).
- [ ] **Step 3: Implement** the one-line branch change above.
- [ ] **Step 4: Run all tests** `.venv/Scripts/python.exe -m pytest tests -q` — expect all passed.
- [ ] **Step 5: Commit (user runs):** `git add deepguard/optimizer/build_optimizer.py tests/test_ms_eff_gcvit_fusion.py` / `git commit -m "🐛 Put cross-attention fusion parameters into the head optimizer group"`

### Task 4: Configs and training entry

**Files:**
- Create: `deepguard/config/ms_eff_gcvit_v2_h_b0/ff++.yaml`, `deepguard/config/ms_eff_gcvit_v2_l_b0/ff++.yaml` (copies of `ms_eff_gcvit_b0/ff++.yaml`, adding under `model:` the comment `# ===== Fusion: cross-attention (query = High / Low) =====` and `fusion: "cross_h"` / `"cross_l"`; everything else identical)
- Modify: `train_eff_gcvit.py` (`--model-ver` choices; arm mapping)
- Test: `tests/test_ms_eff_gcvit_fusion.py` (append)

**Interfaces:**
- Consumes: `MultiScaleEffGCViT(**cfg.model)` with `fusion` key.
- Produces: `--model-ver ms_eff_gcvit_v2_h_b0|ms_eff_gcvit_v2_l_b0`; Run ID arm `v2h`/`v2l` (`DG_ffpp_b0_v2h_{seed}_{date}`). Implement the arm as an exact-name override checked before the existing first-token map, so `ms_eff_gcvit_b0` still maps to `full`.

- [ ] **Step 1: Write failing test** `test_v2_configs_build` for both configs: `MultiScaleEffGCViT(**OmegaConf.load(path).model)` builds, `fusion` matches the directory, `h_*`/`l_*`/`train` settings equal those of the Full config (compare `cfg.model` with `fusion` removed and `cfg.train`).
- [ ] **Step 2: Run** — expect FAIL (files missing).
- [ ] **Step 3: Implement** the two configs and the `train_eff_gcvit.py` edits (targeted patch; check `git diff --stat` stays small).
- [ ] **Step 4: Run all tests**, then record structure numbers with a CPU script (`Params`, Head input, GCViT block count, `torch.utils.flop_counter` GFLOPs at 1×3×224×224) for `ms_eff_gcvit_b0`, `ms_eff_gcvit_v2_h_b0`, `ms_eff_gcvit_v2_l_b0`; print them for the user. Also verify `python -m train_eff_gcvit --help` lists the two names.
- [ ] **Step 5: Commit (user runs):** `git add deepguard/config/ms_eff_gcvit_v2_h_b0 deepguard/config/ms_eff_gcvit_v2_l_b0 train_eff_gcvit.py tests/test_ms_eff_gcvit_fusion.py` / `git commit -m "✨ Add ms_eff_gcvit_v2_h_b0 and ms_eff_gcvit_v2_l_b0 configs and training entry"`

## Self-review notes

- Spec coverage: forward_tokens + block (T1), fusion arg + Head dims + query-only (T2), optimizer head group (T3), configs + arm names (T4), concat backward-compat and shape/Params/FLOPs checks (T2, T4).
- Out of scope per spec: KoDF/B5 configs, timm registration, positional embedding, decoder stacking.

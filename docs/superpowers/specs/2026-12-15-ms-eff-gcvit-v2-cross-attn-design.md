# MS-EffGCViT v2: cross-attention fusion (short design)

## Intent
Full 구조는 Low·High 두 branch를 각각 GCViT로 처리한 뒤 GAP·Concat으로 합친다.
두 branch가 서로의 정보를 직접 참조하는 cross-attention 융합이 단순 결합보다 나은지 확인하는
**추가 실험**이다. 교수님 실험 B~F(필수 21개)에는 포함하지 않는다.

- `ms_eff_gcvit_v2_h`: High 토큰이 query, Low 토큰이 key/value
- `ms_eff_gcvit_v2_l`: Low 토큰이 query, High 토큰이 key/value

## Goals / Non-goals
- Goal: FF++/B0, 시드 2025·2026·2027, 실험 B의 Full 체크포인트와 같은 Test·분할로 비교.
- Non-goal: 기존 모델·체크포인트 변경, KoDF/B5 확장, 위치 임베딩 추가, decoder 다층화.
- Anti-goal: 기본값(`concat`)의 동작이 달라지는 것(기존 Full·High-only 추론이 깨지면 실패).

## Approaches (선택: A)
- **A. cross-attn 블록 1개 (선택)**: LN → cross-attn(heads 4) → residual → MLP → residual. Params 증가가 작아 공정 비교.
- B. decoder 2개 쌓기: 융합 능력은 높지만 용량 효과가 섞임.
- C. self-attn + cross-attn: GCViT가 이미 self-attn을 하므로 중복, 변수 증가.

## Design
1. `GCViT.forward_tokens(x) -> (B,h,w,C)`를 추가하고, `forward`는 이를 호출한 뒤 GAP(출력 동일).
   B0 기준 Low 7×7×192, High 7×7×256 (49토큰).
2. 새 모듈 `CrossAttnFusion(q_dim, kv_dim, heads=4, mlp_ratio=4, drop)`: key/value는 선형층으로 q_dim에 맞춤.
   (`deepguard/layers/transformer.py`에 추가)
3. `MultiScaleEffGCViT(fusion="concat"|"cross_h"|"cross_l")`, 기본 `concat`.
   - `cross_h`: query=High(256), kv=Low(192) → 갱신된 High 토큰을 GAP → Head 입력 256
   - `cross_l`: query=Low(192), kv=High(256) → 갱신된 Low 토큰을 GAP → Head 입력 192
   - query branch의 GAP 벡터 하나만 Head로 넘김(KV branch 벡터는 Head에 직접 연결하지 않음).
4. optimizer: 새 모듈 이름을 `fusion`으로 두고 **Head 그룹(head_lr/head_wd)**에 넣는다(`build_optimizer.py`가 이름으로 그룹을 나누므로 수정 필요).
5. 추가 파일: `deepguard/config/ms_eff_gcvit_v2_h_b0/ff++.yaml`, `ms_eff_gcvit_v2_l_b0/ff++.yaml`
   (Full config + `fusion`), timm 등록 `ms_eff_gcvit_v2_h_b0/…_l_b0`는 추론 단계에서 필요하면 추가.
6. `train_eff_gcvit.py`: `--model-ver` 선택지 추가, Run ID arm `v2h`/`v2l`
   (이름이 `ms_`로 시작하므로 arm 매핑을 전체 이름 기준으로 수정).

## Checks (구현 후)
- 기존 모델: `fusion="concat"`에서 state_dict 키·출력이 변경 전과 동일(Full 체크포인트 로드 + 출력 일치).
- 신규: forward shape (B,1), Params·Head 입력·FLOPs 기록, optimizer 그룹에 새 파라미터 누락 없음.

## Left to the builder
- cross-attn 내부 초기화는 기존 `_init_weights`(trunc_normal, LayerNorm 상수)를 따른다.
- cross-attn 블록은 하나뿐이므로 dropout·drop_path는 적용하지 않는다(사용자 결정). Head의 Dropout(0.1)은 기존 그대로.

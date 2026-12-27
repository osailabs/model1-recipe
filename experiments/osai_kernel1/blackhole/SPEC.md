# Exact Mathematical & Systems Spec: `OSAI-Kernel-1` (`Inkling-2-3.76B-Grafted`) on Tenstorrent Blackhole `p150a`

## 1. Checkpoint & Exact Config (`OSAILABS/model1-seed-ckpt/checkpoints/osai-kernel1-grpo-v2`)
Files in `model_dir` (e.g. `/home/user/models/osai-kernel1-grpo-v2` inside Docker):
- `config.json` (Inkling2Loop base config)
- `graft_config.json` (OSAI graft config)
- `model.safetensors` (`7.32 GB`, 694 tensors)
- `osai_graft.safetensors` (`257 MB`, 128 tensors)
- `tokenizer.json` (`tokenizers.Tokenizer.from_file(...)`, EOS = `199999`)

### Fixed Dimensions (`config.json` + `graft_config.json`)
- `hidden_size` (`D`): `2304` (`72` tiles of 32)
- `num_hidden_layers` (`L_phys`): `24`
  - Preamble: `0..5` (6 layers)
  - Looped Core: `6..17` (`core_start=6, core_end=18`, `n_core=12`, `num_passes=3` -> 36 passes)
  - Coda: `18..23` (6 layers)
  - Total effective layer visits / cache slots: `L_eff = 24 + 2 * 12 = 48`
  - Cache slot mapping:
    - Preamble `0..5`: slot `li` (`0..5`)
    - Core Pass 0 `6..17`: slot `li` (`6..17`)
    - Core Pass 1 `6..17`: slot `24 + (li - 6)` (`24..35`)
    - Core Pass 2 `6..17`: slot `36 + (li - 6)` (`36..47`)
    - Coda `18..23`: slot `li` (`18..23`)
- `layer_types`:
  - `hybrid_sliding` (SWA, `sliding_window_size=1024`): all layers EXCEPT `{5, 11, 17, 23}`
  - `hybrid` (Full causal attention): layers `{5, 11, 17, 23}` (`is_full = (li in (5, 11, 17, 23))`)
- `n_layers_per_attn_res_block`: `6` -> `is_block_boundary = (li % 6 == 0)` (layers `0, 6, 12, 18` start a new residual block!)
- Attention: `num_attention_heads = 24`, `num_key_value_heads = 8`, `head_dim = 128`, `attn_scale = 1 / sqrt(128)`
  - `Q`: `24 * 128 = 3072`, `K`: `8 * 128 = 1024`, `V`: `8 * 128 = 1024`, `O_gate`: `3072`, `O`: `3072 -> 2304`
  - `qk_l2_clip_threshold = 22.627416997969522` (`16 * sqrt(2)`)
  - `d_rel = 16`, `rel_extent = 1024`, `rel_l2_clip_threshold = 8.0`
  - `log_scaling_alpha = 0.1`, `log_scaling_n_floor = 8192`:
    - `tau(pos) = 1.0 + 0.1 * log(max(1.0, (pos + 1.0) / 8192.0))` (multiplies `Q` and `R` on **Full** layers `{5, 11, 17, 23}` ONLY!)
  - `conv_kernel_size = 4`
  - `rms_norm_eps = 1e-6`
- MoE: `n_routed_experts = 32`, `num_experts_per_tok = 8`, `moe_intermediate_size = 384`, `route_scale = 8.0`, `scoring_func = "sigmoid"`, `mlp_gate_softcap = 4.0`, `mlp_up_softcap = 25.0`
- Vocab: `vocab_size = 201024` (`6282` tiles), `unpadded_vocab_size = 200058`, `final_logit_softcapping = 30.0`, `eos_token_id = 199999`
- Active OSAI Grafts (`graft_config.json`):
  - `enable_shared_hub = True`, `d_hub = 384` (all 24 layers)
  - `enable_engrams = True`, `engram_sites = (0, 6, 18)`, `engram_buckets = 65536`, `engram_d_head = 32`
  - `enable_ple = True`, `ple_buckets = 16384`, `d_ple = 64` (all 24 layers)
  - `enable_engram_ple = False`, `enable_engram_kv = False`
  - `enable_loop_moe_bias = True` (`loop_router_bias`: `[3, 12, 32]`)
  - `enable_x0_backout = True` (`alpha_x0`: `[24]`, `alpha_backout`: `[1]`)
  - `enable_ouro_exit = True` (present in weights, not needed for standard full-3-pass generation)
  - `enable_copy_pointer = True`, `d_ptr = 128`

---

## 2. Exact Safetensors Key Map

### `model.safetensors`
- `model.llm.embed.weight` `[201024, 2304]` BF16
- `model.llm.embed_norm.weight` `[2304]` BF16
- `model.llm.norm.weight` `[2304]` BF16
- `model.llm.unembed.weight` `[201024, 2304]` BF16
- `model.llm.attn_res.attn_queries.{i}` for `i in 0..22`: **FEEDS LAYER `i + 1`!!**
  - Layer `0` has NO pre-attention BlockAttnRes (`attention_input is None`).
  - For layer `li in 1..23`: query is `model.llm.attn_res.attn_queries.{li - 1}`:
    - SWA layers: shape `[2304]` -> 1 query `(attn_in,)`
    - Full layers (`5, 11, 17, 23`): shape `[3, 2304]` -> 3 queries `(q_h, k_h, v_h)`!
- `model.llm.attn_res.mlp_queries.{li}` for `li in 0..23`: shape `[2304]` -> 1 query
- `model.llm.attn_res.output_query`: shape `[2304]` -> final pre-norm BlockAttnRes
- `model.llm.middle_cycle_cross_pass_queries` `[24, 2304]` F32 & `model.llm.middle_cycle_cross_pass_kv_queries` `[24, 2304]` F32:
  - For core layer `li = 6 + j` (`j in 0..11`), the 4 message queries `[4, 2304]` for `(Q, K, V, MLP)` are:
    `[q[2*j], kv[2*j], kv[2*j + 1], q[2*j + 1]]`!
- Per physical layer `li in 0..23` (`p = f"model.llm.layers.{li}."`):
  - Norms:
    - SWA (`li not in {5,11,17,23}`): `p + "attn_norm.weight"` `[2304]`
    - Full (`li in {5,11,17,23}`): `p + "q_input_norm.weight"`, `p + "k_input_norm.weight"`, `p + "v_input_norm.weight"` `[2304]`
    - All layers: `p + "mlp_norm.weight"` `[2304]`
  - Loop Message Controllers (ONLY core layers `li in 6..17`, `ctrl in ("attn", "k", "v", "mlp")`):
    - Note: `"attn"` is the `q_message_gate`!
    - `p + f"controllers.{ctrl}.down_weight"` `[64, 4608]` BF16 (`[:, :2304]` multiplies `rms_norm(h)`, `[:, 2304:]` multiplies `rms_norm(msg)`)
    - `p + f"controllers.{ctrl}.forget_weight"` `[2304, 64]` F32
    - `p + f"controllers.{ctrl}.gain_weight"` `[2304, 64]` F32
  - Attention (`a = p + "attn."`):
    - `wq_du.weight` `[3072, 2304]`, `wk_dv.weight` `[1024, 2304]`, `wv_dv.weight` `[1024, 2304]`
    - `gate_attn.weight` `[3072, 2304]`, `wo_ud.weight` `[2304, 3072]`
    - `wr_du.weight` `[384, 2304]` (`24 * 16`), `rel_l2_clip.scale` `[24, 16]`, `rel_logits_proj.proj` `[16, 1024]`
    - `q_l2_clip.scale` `[24, 128]`, `attn_sink_proj.weight` `[24, 2304]`
    - ShortConvs:
      - SWA: `k_sconv.weight` `[1024, 1, 4]` F32, `v_sconv.weight` `[1024, 1, 4]` F32
      - Full (`5,11,17,23`): `k_sconv.static_w` `[4, 1024]` BF16, `k_sconv.weight_proj` `[32, 2304]` BF16 (`8 kv_heads * 4 taps`), `v_sconv.static_w` `[4, 1024]` BF16, `v_sconv.weight_proj` `[32, 2304]` BF16
      - All layers: `p + "attn_sconv.weight"` `[2304, 1, 4]` F32, `p + "mlp_sconv.weight"` `[2304, 1, 4]` F32
  - MoE (`m = p + "mlp."`):
    - `gate.weight` `[32, 2304]` F32, `gate.bias` `[32]` F32 (`e_score_correction_bias`)
    - `experts.w13_weight` `[32, 768, 2304]` BF16 — **INTERLEAVED**: `gate = w13[:, 0::2, :]` `[32, 384, 2304]`, `up = w13[:, 1::2, :]` `[32, 384, 2304]`!!
    - `experts.w2_weight` `[32, 2304, 384]` BF16

### `osai_graft.safetensors`
- `shared_hubs.{li}.gate_up.weight` `[768, 2304]` (CONTIGUOUS split: `g = out[..., :384]`, `u = out[..., 384:]`), `.down.weight` `[2304, 384]`
- `engrams.{idx}.tab_bi.weight`, `.tab_tri.weight`, `.tab_skip.weight` `[65536, 32]`, `.proj.weight` `[2304, 96]`, `.gate_proj.weight` `[2304, 2304]`, `.gate_proj.bias` `[2304]`, `.res_scale` `[2304]` F32 (for `idx, li in enumerate((0, 6, 18))`)
- `ples.{li}.emb.weight` `[16384, 64]`, `.proj.weight` `[2304, 64]`
- `loop_router_bias` `[3, 12, 32]` F32
- `alpha_x0` `[24]` F32, `alpha_backout` `[1]` F32
- `copy_pointer.q_proj.weight` `[128, 2304]`, `.k_proj.weight` `[128, 2304]`, `.copy_offset.weight` `[1, 2304]`, `.copy_offset.bias` `[1]`, `.qk_scale` scalar F32, `.log_slope_raw` scalar F32

---

## 3. Exact Mathematical Equations

1. **RMSNorm:** `rms_norm(x, w=None, eps=1e-6) = (x / sqrt(mean(x^2, -1) + eps)) * w` (unweighted if `w is None`).
2. **L2Clip:** `l2_clip(x, scale=None, thr=T)`:
   - If `scale is not None`: `x = x * scale`
   - `nrm = sqrt(sum(x^2, -1, keepdims=True))`
   - `return x * (T / maximum(nrm, T))`
3. **BlockAttentionResidual / MessageAttentionResidual (`mix(normed_blocks, partial, query)`):**
   - `p_norm = rms_norm(partial, None, 1e-6)`
   - `K = concat([normed_blocks, p_norm], axis=-2)` -> `[..., S+1, D]`
   - `scores = (K @ query.T) / sqrt(D)` -> `[..., Q, S+1]`
   - `w = softmax(scores, axis=-1)`
   - `out = w @ K` -> `[..., Q, D]`
   - **Block boundary rule:**
     - `is_block_boundary = (li % 6 == 0)`
     - Before attention: `block_residual = h`
     - After `attn_out`:
       - If `is_block_boundary`: `residual = attn_out`; `nb_for_mlp = concat([normed_blocks, rms_norm(block_residual)])`
       - Else: `residual = block_residual + attn_out`; `nb_for_mlp = normed_blocks`
     - After layer finishes (`new_h = residual + mlp_out + grafts`):
       - If `is_block_boundary`: `normed_blocks = concat([normed_blocks, rms_norm(block_residual)])` (i.e. `normed_blocks = nb_for_mlp`!)
       - `h = new_h`
   - **Loop pass handoff:**
     - After preamble (`0..5`): save `pre_loop_h = h`, `pre_loop_nb = normed_blocks` (`num_pre_blocks = 1`, from layer 0!).
     - Pass 0 (`6..17`): runs normally; save `h_pass0 = new_h` at `li == 17`!
     - Pass `p in (1, 2)`:
       - `normed_prev_blocks = normed_blocks[..., num_pre_blocks + 1 :, :]` (NOTE `+ 1` skips layer 6's pushed prelude block! So `normed_prev_blocks` has 1 block = layer 12's boundary push!)
       - `prev_h = h`
       - Reset `h = pre_loop_h`, `normed_blocks = pre_loop_nb`
       - Each core layer `li = 6 + j` computes `messages = mix(normed_prev_blocks, prev_h, msg_q[j])` (`[4, D]` = `q_msg, k_msg, v_msg, mlp_msg`).
4. **MessageGate (`control(h, msg, ctrl)`):**
   - `gh = rms_norm(h) @ down[:, :D].T + rms_norm(msg) @ down[:, D:].T` (`[64]`)
   - `fg = tanh(gh @ forget_weight.T)`, `mg = tanh(gh @ gain_weight.T)`
   - `return (1.0 - fg) * h + mg * msg`
5. **Static 4-tap ShortConv (`w` shape `[C, 1, 4]`):**
   - `y[t] = (x[t] + w[:, 0, 3]*x[t] + w[:, 0, 2]*x[t-1] + w[:, 0, 1]*x[t-2] + w[:, 0, 0]*x[t-3]) / sqrt(5)`
   - Note: each of the 48 cache slots maintains 4 independent 3-step histories: `(k_sconv[1024], v_sconv[1024], attn_sconv[2304], mlp_sconv[2304])`!
6. **Dynamic 4-tap ShortConv (Full layers `5, 11, 17, 23` K & V, `static_w` `[4, 1024]`, `weight_proj` `[32, 2304]`):**
   - `dw = (dyn_in @ weight_proj.T).reshape(..., 8, 1, 4)` (`dw[..., 0]` = lag 0, `dw[..., 3]` = lag 3)
   - `sw = static_w.T.reshape(8, 128, 4)` (`sw[..., 0]` = lag 0, `sw[..., 3]` = lag 3)
   - `y[t] = (x[t] + sum_{lag=0..3} x[t - lag] * (sw[..., lag] + dw[..., lag])) / 3.0` (`1 / sqrt(9)`)
7. **Attention with FastRPB & Dynamic Sink:**
   - `q = l2_clip(wq(q_in).reshape(24, 128), q_l2_clip.scale, 22.627416997969522)`
   - `k = l2_clip(k_sconv(wk(k_in)).reshape(8, 128), None, 22.627416997969522)`
   - `v = rms_norm(v_sconv(wv(v_in)).reshape(8, 128), None, 1e-6)`
   - `r = l2_clip(wr(q_in).reshape(24, 16), rel_l2_clip.scale, 8.0)`
   - If `is_full`: `q = q * tau`, `r = r * tau`
   - `rel_logits = r @ rel_logits_proj.proj` (`[24, 1024]`)
   - `sink = attn_sink_proj(q_in)` (`[24]`)
   - For query at `pos_q`, key at `pos_k <= pos_q` (and `pos_q - pos_k < 1024` if SWA):
     - `score = (q · k) / sqrt(128) + rel_logits[h, min(pos_q - pos_k, 1023)]`
     - `lse = logsumexp(score)`
     - `out = (softmax(score) @ V) * sigmoid(lse - sink)`
   - `out = out * sigmoid(gate_attn(q_in))`
   - `attn_out = attn_sconv(wo_ud(out))`
8. **MoE + SITU + SharedSwiGLUHub:**
   - `logits = mlp_in @ gate.weight.T + (loop_router_bias[pass, li-6] if core else 0)` (FP32!)
   - `scores = sigmoid(logits)`
   - `top_idx = topk(scores + gate.bias, k=8)`
   - `weights = scores[top_idx]; weights = (weights / (sum(weights) + 1e-20)) * 8.0`
   - For each active expert `e`:
     - `g = mlp_in @ w13[e, 0::2, :].T`, `u = mlp_in @ w13[e, 1::2, :].T`
     - `act = (4.0 * tanh(g / 4.0) * sigmoid(g)) * (25.0 * tanh(u / 25.0))`
     - `out += weights[e] * (act @ w2[e].T)`
   - `hub_gu = mlp_in @ shared_hub.gate_up.T`; `out += (silu(hub_gu[:384]) * hub_gu[384:]) @ shared_hub.down.T`
   - `mlp_out = mlp_sconv(out)`
9. **Post-Layer OSAI Grafts (exact order!):**
   - Engram (if `li in (0, 6, 18)`):
     - `h_bi = ((x0 * 1000003) ^ (x1 * 9176 + 17)) & 65535`
     - `h_tri = ((x0 * 1000003) ^ (x1 * 9176) ^ (x2 * 1315423911 + 31)) & 65535`
     - `h_skip = ((x0 * 2654435761) ^ (x2 * 2246822519 + 53)) & 65535`
     - `e = concat([tab_bi[h_bi], tab_tri[h_tri], tab_skip[h_skip]])` (`[96]`)
     - `out = out + (sigmoid(gate_proj(out)) * proj(e)) * res_scale`
   - PLE (all 24 layers): `out = out + ple.proj(ple.emb[x0 & 16383])`
   - X0 (all 24 layers): `out = out + alpha_x0[li] * x0`
   - Backout (at `li == 23` ONLY, right after X0): `out = out - alpha_backout[0] * h_pass0`
10. **Final Output + Copy Pointer:**
    - `h = mix(normed_blocks, h, output_query)[0]`
    - `h = rms_norm(h, model.llm.norm.weight, 1e-6)`
    - `v_logits = 30.0 * tanh((h @ unembed.weight[:200058].T) / 30.0)`
    - `UnifiedCopyPointerHead` (optional toggle, default enabled for exact parity!):
      - `h_n = rms_norm(h, None, 1e-6)`
      - `q_t = rms_norm(h_n @ cp.q_proj.T, None, 1e-6)` (`[128]`)
      - `k_raw = rms_norm(h_n @ cp.k_proj.T, None, 1e-6)` (`[128]`)
      - Half-shifted key: `k[t] = concat([k_raw[t-1, :64], k_raw[t, 64:]])` (zero-padded at `t=0`)
      - `p_scores[j] = (q_t · k[j]) * (qk_scale / sqrt(128)) + copy_offset(h_n) + log_prior[t - j]`
      - `log_prior[d] = -softplus(log_slope_raw).clip(max=4.0) * log(|d - 1| + 1)` (row-logsoftmax normalized over `0..t`)
      - `logz_v = logsumexp(v_logits)`; `both = softmax(concat([v_logits, p_scores + logz_v]) / T)`; scatter-add copy probs onto `all_ids`!

---

## 4. Shared Python Interfaces Across Modules

### `ttnn_engine.py` must expose:
```python
class BlackholeOSAIKernel1Engine:
    def __init__(
        self,
        model_dir: str | Path,
        cache_dir: str | Path | None = None,
        *,
        max_seq: int = 4096,
        max_batch: int = 8,
        weight_dtype: str = "bfp8",  # "bfp8" or "bfp4"
        enable_copy_pointer: bool = True,
        enable_trace: bool = True,
    ) -> None: ...

    def generate_batch(
        self,
        prompts_or_ids: list[str] | list[list[int]],
        *,
        max_new_tokens: int = 1024,
        temperature: float = 0.0,
        top_p: float = 0.95,
        stop: list[str] | None = None,
    ) -> list[dict[str, Any]]:
        """Returns list of {text, token_ids, prompt_tokens, completion_tokens, finish_reason, prefill_ms, decode_ms, tok_per_s}."""

    def reload(self, new_model_dir: str | Path, new_cache_dir: str | Path | None = None) -> None: ...
    def close(self) -> None: ...
```

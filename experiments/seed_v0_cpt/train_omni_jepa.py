"""100% Shared-Trunk Omni-JEPA Training & Controlled Vision-Primer A/B on `SeedV0Model` (Arm A2).

No separate Vision Transformer, no NCM! Runs raw image patches (`RingPatchRetina`, ~0.35M params)
and text tokens straight through the **exact same `Preamble -> Core(4) x R -> Coda` weights** of
`SeedV0Model` (`OSAI-Softmax + Gaussian-Lens + SparseQuatMoE + PLE + Engrams`):
  - **Multi-Block Spatial I-JEPA:** masks 4 contiguous rectangular blocks on `8x8` patch grid,
    predicts frozen EMA shared-trunk `192`-d latents (zero pixel reconstruction!).
  - **World-Model State-Transition JEPA:** `(img_before, plain-English action) -> z(img_after)`
    with hard-negative contrast against both other scenes and `z(img_before)`.
  - **Bidirectional Cross-Modal `V <-> T` JEPA + Symmetric InfoNCE + Joint `SIGReg`:** aligns
    image and text in the exact same `192`-d isotropic latent manifold.
  - **Grounded Prefix-LM VLM CE + Interleaved `OSAILABS` Text CPT:** preserves & tests cross-modal
    transfer on pure-text 4-domain STEM BPB and 160-prompt OOD reasoning!

Vision curriculum modes (`--vision-mix`):
  - `real_only`: Cold-start directly on real-world `LLaVA-ReCap-558K` + `FineVision` scenes.
  - `vision_primer`: Front-loaded Vision TinyStories (`imagenet-1k-vl-enriched`, `clevr`,
    `clevr_math`, `coco_colors`) + programmatic `256x256` Vision-World Primer (static STEM +
    `(Before, Action -> After)` World-Model Transitions).
  - `primer_then_real`: Front-loads `vision_primer` for `--primer-steps`, then smoothly cosine-tapers
    (`30% -> 5%` primer) into `real_only` for the remaining steps!
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from experiments.seed_v0_cpt.hf_sync import (
    DEFAULT_PRIVATE_CKPT_REPO,
    upload_checkpoint_tag,
)
from experiments.seed_v0_cpt.kernels import chunked_linear_ce
from experiments.seed_v0_cpt.model import SeedV0Model
from experiments.seed_v0_cpt.omni_jepa import (
    VISION_END_ID,
    VISION_PATCH_ID,
    VISION_START_ID,
    OmniJepaConfig,
    SharedTrunkOmniJepa,
    build_prefix_lm_rope_and_mask,
)
from experiments.seed_v0_cpt.optim import BatchedMuonAdamW
from experiments.seed_v0_cpt.tokenizer import Model1Tokenizer64K
from experiments.seed_v0_cpt.train_cpt import (
    DEFAULT_DOMAIN_REPOS,
    StreamingHFMixLoader,
    build_eval_batches,
    cosine_warmup_scale,
    discover_domain_pools,
    evaluate_domains,
)
from experiments.seed_v0_cpt.train_vision_jepa import (
    DEFAULT_VISION_SOURCES,
    StreamingHFVisionLoader,
    VisionSourceSpec,
    _pack_multimodal_batch,
    build_vision_eval_batches,
    discover_vision_pools,
)
from experiments.seed_v0_cpt.vision_world_primer import (
    StaticVisionSample,
    StreamingVisionWorldPrimer,
    WorldTransitionSample,
    build_world_primer_eval,
)

# Clean, low-entropy "Vision TinyStories" HF sources (all verified ungated, embedded Parquets!)
VISION_TINYSTORIES_SOURCES: tuple[VisionSourceSpec, ...] = (
    VisionSourceSpec(
        name="imagenet_vl",
        repo_id="visual-layer/imagenet-1k-vl-enriched",
        subdir_prefix="data/",
        weight=0.35,
        schema_kind="imagenet_vl",
        label_prefix="Label",
        min_target_len=3,
    ),
    VisionSourceSpec(
        name="fv_clevr",
        repo_id="HuggingFaceM4/FineVision",
        subdir_prefix="clevr/",
        weight=0.25,
        schema_kind="finevision",
        min_corr_rating=0,
        min_vis_dep=0,
        min_target_len=1,
    ),
    VisionSourceSpec(
        name="fv_clevr_math",
        repo_id="HuggingFaceM4/FineVision",
        subdir_prefix="clevr_math/",
        weight=0.20,
        schema_kind="finevision",
        min_corr_rating=0,
        min_vis_dep=0,
        min_target_len=1,
    ),
    VisionSourceSpec(
        name="fv_coco_colors",
        repo_id="HuggingFaceM4/FineVision",
        subdir_prefix="coco_colors/",
        weight=0.20,
        schema_kind="finevision",
        min_corr_rating=0,
        min_vis_dep=0,
        min_target_len=4,
    ),
)


def _download_hf_checkpoint_subpath(
    repo_id: str,
    subpath: str,
    local_root: Path,
) -> tuple[Path, Path]:
    """Download tokenizer + arbitrary private HF checkpoint subpath (`checkpoints/...`)."""
    import os

    from huggingface_hub import HfApi, snapshot_download  # type: ignore[import-not-found]

    token = os.environ.get("HF_TOKEN")
    api = HfApi(token=token)
    info = api.repo_info(repo_id=repo_id, repo_type="model")
    if not info.private:
        raise RuntimeError(f"Refusing to pull from non-private checkpoint repo {repo_id}")
    sub_clean = subpath.strip("/")
    snapshot_download(
        repo_id=repo_id,
        repo_type="model",
        local_dir=str(local_root),
        allow_patterns=["tokenizer/*", f"{sub_clean}/*"],
        token=token,
    )
    return local_root / sub_clean, local_root / "tokenizer"


def _pack_static_primer_batch(
    samples: list[StaticVisionSample],
    tokenizer: Model1Tokenizer64K,
    *,
    n_vis_tokens: int,
    max_text_len: int,
) -> dict[str, np.ndarray]:
    decoded = [(s.image, s.prompt, s.target) for s in samples]
    return _pack_multimodal_batch(
        decoded, tokenizer, n_vis_tokens=n_vis_tokens, max_text_len=max_text_len
    )


def _pack_transition_batch(
    samples: list[WorldTransitionSample],
    tokenizer: Model1Tokenizer64K,
    *,
    n_vis_tokens: int,
    max_action_len: int = 48,
) -> dict[str, np.ndarray]:
    """Pack `(img_before, action_text, img_after)` into tensors for World-Model Transition JEPA."""
    b_sz = len(samples)
    vis_pref = n_vis_tokens + 2
    seq_len = vis_pref + max_action_len
    pad_id = tokenizer.pad_id
    eod_id = tokenizer.eod_id

    img_before = np.stack([s.img_before for s in samples], axis=0)
    img_after = np.stack([s.img_after for s in samples], axis=0)
    act_ids = np.full((b_sz, seq_len), pad_id, dtype=np.int64)
    act_toks_list = tokenizer.encode_ordinary_batch(
        [f"Action: {s.action_text}" for s in samples], num_threads=4
    )
    for i, toks in enumerate(act_toks_list):
        act_ids[i, 0] = VISION_START_ID
        act_ids[i, 1 : 1 + n_vis_tokens] = VISION_PATCH_ID
        act_ids[i, 1 + n_vis_tokens] = VISION_END_ID
        use = [*toks[: max(1, max_action_len - 1)], eod_id][:max_action_len]
        act_ids[i, vis_pref : vis_pref + len(use)] = use
    return {
        "img_before": img_before,
        "img_after": img_after,
        "action_ids": act_ids,
    }


def _to_torch_batch(batch: dict[str, np.ndarray], device: torch.device) -> dict[str, torch.Tensor]:
    return {k: torch.from_numpy(v).to(device, non_blocking=True) for k, v in batch.items()}


def _build_omni_optimizer(
    model: SeedV0Model,
    omni: SharedTrunkOmniJepa,
    *,
    lr_trunk: float,
    lr_omni: float,
    weight_decay: float,
) -> BatchedMuonAdamW:
    """Separate gentle LR on pretrained shared trunk vs higher LR on fresh Retina + JEPA predictors."""
    muon_trunk: list[nn.Parameter] = []
    adam_trunk: list[nn.Parameter] = []
    nodecay_trunk: list[nn.Parameter] = []
    table_trunk: list[nn.Parameter] = []
    seen: set[int] = set()

    for name, p in model.named_parameters():
        if not p.requires_grad or id(p) in seen:
            continue
        seen.add(id(p))
        if "engram_banks" in name or "ple_bank.table" in name:
            table_trunk.append(p)
        elif p.ndim >= 2 and "tok_emb" not in name and "lm_head" not in name and p.shape[0] >= 16 and p.shape[1] >= 16:
            muon_trunk.append(p)
        elif p.ndim == 1 or "alpha" in name or "norm" in name or "bias" in name:
            nodecay_trunk.append(p)
        else:
            adam_trunk.append(p)

    omni_decay: list[nn.Parameter] = []
    omni_nodecay: list[nn.Parameter] = []
    for name, p in omni.named_parameters():
        if not p.requires_grad or id(p) in seen:
            continue
        seen.add(id(p))
        if p.ndim >= 2 and "norm" not in name:
            omni_decay.append(p)
        else:
            omni_nodecay.append(p)

    groups: list[dict[str, Any]] = []
    if muon_trunk:
        groups.append({"params": muon_trunk, "lr": lr_trunk, "weight_decay": weight_decay, "kind": "muon_2d", "tag": "muon"})
    if adam_trunk:
        groups.append({"params": adam_trunk, "lr": lr_trunk * 1.5, "weight_decay": weight_decay, "kind": "adamw", "tag": "adamw"})
    if nodecay_trunk:
        groups.append({"params": nodecay_trunk, "lr": lr_trunk * 2.0, "weight_decay": 0.0, "kind": "adamw", "tag": "nodecay"})
    if table_trunk:
        groups.append({"params": table_trunk, "lr": lr_trunk * 3.0, "weight_decay": 0.0, "kind": "adamw", "tag": "table"})
    if omni_decay:
        groups.append({"params": omni_decay, "lr": lr_omni, "weight_decay": weight_decay, "kind": "adamw", "tag": "omni"})
    if omni_nodecay:
        groups.append({"params": omni_nodecay, "lr": lr_omni, "weight_decay": 0.0, "kind": "adamw", "tag": "omni_nd"})

    return BatchedMuonAdamW(groups, ortho_mode="polar_express", cautious_wd=True)


@torch.no_grad()
def evaluate_omni_multimodal(
    model: SeedV0Model,
    ema_model: SeedV0Model,
    omni: SharedTrunkOmniJepa,
    eval_batches: list[dict[str, np.ndarray]],
    *,
    device: torch.device,
    n_loops: int,
) -> dict[str, float]:
    """Evaluate real vs shuffled VLM CE (grounding gap), 64-way retrieval R@1/R@5, & Multi-Block I-JEPA."""
    was_m, was_o = model.training, omni.training
    model.eval()
    omni.eval()
    use_bf16 = device.type == "cuda"

    ce_real_l, ce_shuf_l, img_j_l, v2t_l, r1_l, r5_l, cos_off_l = [], [], [], [], [], [], []
    for raw in eval_batches:
        b = _to_torch_batch(raw, device)
        imgs = b["images"]
        mm_ids = b["mm_ids"]
        mm_tgt = b["mm_targets"]
        txt_ids = b["txt_ids"]
        txt_mask = b["txt_mask"]
        bs = imgs.shape[0]
        if bs < 2:
            continue

        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            hv_r, _ = omni.forward_vlm_prefix_lm(model, imgs, mm_ids, n_loops=n_loops)
            ce_r = chunked_linear_ce(hv_r, model.lm_head.weight, mm_tgt, ignore_index=-100)

            imgs_shuf = torch.roll(imgs, shifts=1, dims=0)
            hv_s, _ = omni.forward_vlm_prefix_lm(model, imgs_shuf, mm_ids, n_loops=n_loops)
            ce_s = chunked_linear_ce(hv_s, model.lm_head.weight, mm_tgt, ignore_index=-100)

            _, z_vis_e, _, _, _, _ = omni.encode_image_shared(ema_model, imgs, n_loops=n_loops, use_target_proj=True)
            _, st_ij = omni.compute_multiblock_ijepa_loss(
                model, ema_model, imgs, n_loops=n_loops, cached_ema_z_all=z_vis_e
            )
            _, z_vis_o, _, _, _, _ = omni.encode_image_shared(model, imgs, n_loops=n_loops, use_target_proj=False)
            _, z_txt_o = omni.encode_text_shared(model, txt_ids, n_loops=n_loops, use_target_proj=False)
            _, st_cm = omni.compute_cross_modal_jepa_loss(
                model,
                ema_model,
                imgs,
                txt_ids,
                txt_mask,
                n_loops=n_loops,
                cached_z_vis_online=z_vis_o,
                cached_z_vis_ema=z_vis_e,
            )

            # 64-way Retrieval R@1 / R@5 + off-diag visual diversity cosine
            pred_t = omni.v2t_predictor(omni.v2t_query.expand(bs, 1, -1), z_vis_o).squeeze(1)
            v_u = F.normalize(pred_t.float(), dim=-1, eps=1e-6)
            wm = txt_mask.float().unsqueeze(-1)
            t_pool = (z_txt_o.float() * wm).sum(dim=1) / wm.sum(dim=1).clamp_min(1.0)
            t_u = F.normalize(t_pool, dim=-1, eps=1e-6)
            sim = v_u @ t_u.t()
            lbl = torch.arange(bs, device=device)
            r1 = float((sim.argmax(dim=-1) == lbl).float().mean().item()) * 100.0
            k5 = min(5, bs)
            top5 = sim.topk(k5, dim=-1).indices
            r5 = float((top5 == lbl.unsqueeze(1)).any(dim=-1).float().mean().item()) * 100.0

            zv_pool = F.normalize(z_vis_o.float().mean(dim=1), dim=-1, eps=1e-6)
            off_m = ~torch.eye(bs, dtype=torch.bool, device=device)
            off_cos = float((zv_pool @ zv_pool.t())[off_m].mean().item())

        ce_real_l.append(float(ce_r.item()))
        ce_shuf_l.append(float(ce_s.item()))
        img_j_l.append(st_ij["img_jepa_sl1"])
        v2t_l.append(st_cm["v2t_sl1"])
        r1_l.append(r1)
        r5_l.append(r5)
        cos_off_l.append(off_cos)

    if was_m:
        model.train()
    if was_o:
        omni.train()
    ce_r_m = float(np.mean(ce_real_l)) if ce_real_l else 0.0
    ce_s_m = float(np.mean(ce_shuf_l)) if ce_shuf_l else 0.0
    return {
        "vlm_ce_real": round(ce_r_m, 4),
        "vlm_ce_shuf": round(ce_s_m, 4),
        "grounding_gap": round(ce_s_m - ce_r_m, 4),
        "ret_r1_pct": round(float(np.mean(r1_l)) if r1_l else 0.0, 2),
        "ret_r5_pct": round(float(np.mean(r5_l)) if r5_l else 0.0, 2),
        "vis_off_cos": round(float(np.mean(cos_off_l)) if cos_off_l else 0.0, 4),
        "v2t_sl1": round(float(np.mean(v2t_l)) if v2t_l else 0.0, 4),
        "img_jepa_sl1": round(float(np.mean(img_j_l)) if img_j_l else 0.0, 4),
    }


@torch.no_grad()
def evaluate_world_transitions(
    model: SeedV0Model,
    ema_model: SeedV0Model,
    omni: SharedTrunkOmniJepa,
    trans_batch: dict[str, np.ndarray],
    *,
    device: torch.device,
    n_loops: int,
) -> dict[str, float]:
    """Evaluate held-out World-Model State-Transition JEPA (`(img_before, action) -> z(img_after)`)."""
    was_m, was_o = model.training, omni.training
    model.eval()
    omni.eval()
    use_bf16 = device.type == "cuda"
    b = _to_torch_batch(trans_batch, device)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
        _, st = omni.compute_transition_jepa_loss(
            model, ema_model, b["img_before"], b["action_ids"], b["img_after"], n_loops=n_loops
        )
    if was_m:
        model.train()
    if was_o:
        omni.train()
    return {k: round(v, 3) for k, v in st.items()}


@torch.no_grad()
def evaluate_text_ood_160(
    model: SeedV0Model,
    tokenizer: Model1Tokenizer64K,
    *,
    device: torch.device,
    n_loops: int,
    per_family: int = 32,
    seed: int = 2026,
) -> dict[str, dict[str, float]]:
    """Exact 160-prompt pure-text OOD reasoning evaluation (verifies zero degradation / cross-modal lift!)."""
    from experiments.seed_v0_cpt.train_base_rl import (
        _sample_counterfactual,
        _sample_logic_bind,
        _sample_math_algebra,
        _sample_math_arith_s1,
        _sample_math_arith_s2,
    )

    was_train = model.training
    model.eval()
    use_bf16 = device.type == "cuda"
    rng = random.Random(seed)
    samplers = {
        "arith_s1": _sample_math_arith_s1,
        "arith_s2": _sample_math_arith_s2,
        "algebra": _sample_math_algebra,
        "logic_bind": _sample_logic_bind,
        "counterfactual": _sample_counterfactual,
    }
    out: dict[str, dict[str, float]] = {}
    for fam, fn in samplers.items():
        seqs: list[list[int]] = []
        a_starts: list[int] = []
        for _ in range(int(per_family)):
            task = fn(rng, ood=True)
            p_t = [tokenizer.eod_id, *tokenizer.encode_ordinary(task.prompt)]
            a_t = tokenizer.encode_ordinary(" " + task.gold.strip())
            if not a_t:
                continue
            seqs.append(p_t + a_t)
            a_starts.append(len(p_t))
        t_len = max(len(s) for s in seqs) - 1
        inp = torch.full((len(seqs), t_len), tokenizer.pad_id, dtype=torch.long, device=device)
        tgt = torch.full((len(seqs), t_len), -100, dtype=torch.long, device=device)
        amask = torch.zeros((len(seqs), t_len), dtype=torch.bool, device=device)
        for i, (s, a0) in enumerate(zip(seqs, a_starts, strict=True)):
            L = len(s) - 1
            inp[i, :L] = torch.tensor(s[:-1], dtype=torch.long, device=device)
            tgt[i, :L] = torch.tensor(s[1:], dtype=torch.long, device=device)
            amask[i, max(0, a0 - 1) : L] = True
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            hv, _ = model.run_trunk(inp, n_loops=n_loops)
            lg = F.linear(hv[amask], model.lm_head.weight.to(hv.dtype)).float()
            y_act = tgt[amask]
            nll = float(F.cross_entropy(lg, y_act).item())
            ok = torch.ones_like(amask, dtype=torch.bool)
            ok[amask] = lg.argmax(dim=-1) == y_act
            acc = float(ok.all(dim=1).float().mean().item()) * 100.0
        out[fam] = {"acc": round(acc, 2), "nll": round(nll, 4)}
    out["mean"] = {
        "acc": round(sum(v["acc"] for v in out.values()) / max(1, len(out)), 2),
        "nll": round(sum(v["nll"] for v in out.values()) / max(1, len(out)), 4),
    }
    if was_train:
        model.train()
    return out


@torch.no_grad()
def sample_omni_captions(
    model: SeedV0Model,
    omni: SharedTrunkOmniJepa,
    eval_batch: dict[str, np.ndarray],
    tokenizer: Model1Tokenizer64K,
    *,
    device: torch.device,
    n_loops: int,
    n_samples: int = 2,
    max_new_tokens: int = 36,
) -> list[dict[str, str]]:
    """Greedy caption generation via 100% shared Prefix-LM trunk."""
    was_m, was_o = model.training, omni.training
    model.eval()
    omni.eval()
    use_bf16 = device.type == "cuda"
    imgs_all = torch.from_numpy(eval_batch["images"][:n_samples]).to(device)
    mm_ids_all = eval_batch["mm_ids"][:n_samples]
    mm_tgt_all = eval_batch["mm_targets"][:n_samples]

    vis_emb_all, rows, cols, _, _ = omni.retina(imgs_all)
    n_vis = vis_emb_all.shape[1]
    d_head = model.cfg.d_ring // model.cfg.n_heads
    vis_pref = n_vis + 2

    out: list[dict[str, str]] = []
    for i in range(imgs_all.shape[0]):
        # Extract prompt prefix up to first answer token
        tgt_row = mm_tgt_all[i]
        ans_pos = np.where(tgt_row != -100)[0]
        start_pos = int(ans_pos[0]) + 1 if len(ans_pos) > 0 else vis_pref
        ref_toks = [int(t) for t in tgt_row[tgt_row != -100] if int(t) != tokenizer.eod_id][:48]
        cur = torch.tensor(mm_ids_all[i, :start_pos], dtype=torch.long, device=device).unsqueeze(0)
        vis_i = vis_emb_all[i : i + 1]
        gen: list[int] = []
        for _ in range(int(max_new_tokens)):
            rope_cs, p_mask = build_prefix_lm_rope_and_mask(n_vis, cur.shape[1], rows, cols, d_head, device)
            vmask = cur == VISION_PATCH_ID
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                hv, _ = model.run_trunk(
                    cur,
                    n_loops=n_loops,
                    visual_embeds=vis_i,
                    visual_mask=vmask,
                    rope_cos_sin=rope_cs,
                    is_causal=True,
                    attn_mask=p_mask,
                )
                lg = F.linear(hv[:, -1:, :], model.lm_head.weight.to(hv.dtype)).float()
            nxt = int(lg.argmax(dim=-1).item())
            if nxt == tokenizer.eod_id:
                break
            gen.append(nxt)
            cur = torch.cat((cur, torch.tensor([[nxt]], dtype=torch.long, device=device)), dim=1)
        out.append(
            {
                "gen": tokenizer.decode(gen).replace("\n", " "),
                "ref": tokenizer.decode(ref_toks).replace("\n", " "),
            }
        )
    if was_m:
        model.train()
    if was_o:
        omni.train()
    return out


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="100% Shared-Trunk Omni-JEPA (SeedV0Model Arm A2)")
    p.add_argument("--run-tag", type=str, required=True)
    p.add_argument("--hf-repo", type=str, default=DEFAULT_PRIVATE_CKPT_REPO)
    p.add_argument(
        "--seed-subpath",
        type=str,
        default="checkpoints/seedv0_non_ncm_primer/seedv0-a2-rung0-ts2-pm4ep",
        help="Private HF checkpoint subpath inside --hf-repo",
    )
    p.add_argument(
        "--vision-mix",
        type=str,
        default="primer_then_real",
        choices=["real_only", "vision_primer", "primer_then_real"],
    )
    p.add_argument("--steps", type=int, default=1500)
    p.add_argument("--primer-steps", type=int, default=750, help="Front-load primer steps in primer_then_real")
    p.add_argument("--taper-start", type=float, default=0.30, help="Primer ratio right after --primer-steps")
    p.add_argument("--taper-end", type=float, default=0.05, help="Final primer replay ratio")
    p.add_argument("--trans-every", type=int, default=2, help="Run World-Model Transition JEPA every N primer steps")
    p.add_argument("--text-every", type=int, default=3, help="Interleave curated OSAILABS text CPT every N steps")
    p.add_argument("--batch-size", type=int, default=48)
    p.add_argument("--image-size", type=int, default=256)
    p.add_argument("--max-text-len", type=int, default=96)
    p.add_argument("--n-loops", type=int, default=3)
    p.add_argument("--lr-trunk", type=float, default=1.2e-4)
    p.add_argument("--lr-omni", type=float, default=6e-4)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--warmup-steps", type=int, default=80)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--w-vlm-ce", type=float, default=1.0)
    p.add_argument("--w-ijepa", type=float, default=1.0)
    p.add_argument("--w-xmodal", type=float, default=1.0)
    p.add_argument("--w-trans", type=float, default=1.0)
    p.add_argument("--log-every", type=int, default=50)
    p.add_argument("--eval-every", type=int, default=375)
    p.add_argument("--eval-tokens-per-domain", type=int, default=32768)
    p.add_argument("--work-dir", type=Path, default=Path("/content/osai_cpt"))
    p.add_argument("--ckpt-cache", type=Path, default=Path("/content/checkpoints/model1-seed-ckpt"))
    p.add_argument("--hf-push-final", action="store_true", help="Push final checkpoint privately to --hf-repo")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")
    use_bf16 = device.type == "cuda"

    ckpt_dir, tok_dir = _download_hf_checkpoint_subpath(args.hf_repo, args.seed_subpath, args.ckpt_cache)
    tokenizer = Model1Tokenizer64K(tok_dir)
    model, _ = SeedV0Model.load_safetensors_dir(ckpt_dir, device=device)
    model.train()

    # Shared EMA trunk (discarded at inference = 0 extra inference params!)
    ema_model = copy.deepcopy(model).eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)

    omni_cfg = OmniJepaConfig(
        n_rings=model.cfg.n_rings,
        d_ring=model.cfg.d_ring,
        d_jepa=192,
        w_img_jepa=args.w_ijepa,
        w_trans_jepa=args.w_trans,
    )
    omni = SharedTrunkOmniJepa(omni_cfg).to(device)
    n_vis_tokens = (args.image_size // (omni_cfg.patch_size * omni_cfg.merge_stride)) ** 2

    trunk_p = sum(p.numel() for p in model.parameters())
    retina_p = sum(p.numel() for p in omni.retina.parameters())
    pred_p = sum(p.numel() for p in omni.parameters() if p.requires_grad) - retina_p
    print(
        f"[OMNI-JEPA SHARED TRUNK] run={args.run_tag} | seed={args.seed_subpath} | mix={args.vision_mix} | "
        f"trunk={trunk_p / 1e6:.2f}M (n_rings={model.cfg.n_rings}, d={model.d_model}, R={args.n_loops}) | "
        f"retina={retina_p / 1e6:.2f}M | train_only_jepa_preds={pred_p / 1e6:.2f}M | n_vis={n_vis_tokens}",
        flush=True,
    )

    # 1. Held-out Eval Sets (Real Images, Vision-World Primer Static + Transitions, & Pure-Text OSAILABS!)
    vis_cache = Path(args.work_dir) / "hf_vision_cache"
    real_pools = discover_vision_pools(DEFAULT_VISION_SOURCES)
    real_eval_batches, _, _ = build_vision_eval_batches(
        real_pools,
        tokenizer,
        image_size=args.image_size,
        n_vis_tokens=n_vis_tokens,
        max_text_len=args.max_text_len,
        eval_size=min(128, args.batch_size * 2),
        batch_size=min(64, args.batch_size),
        cache_dir=vis_cache,
    )
    static_ev_samples, trans_ev_samples = build_world_primer_eval(
        n_static=min(64, args.batch_size),
        n_trans=min(64, args.batch_size),
        image_size=args.image_size,
        seed=99991,
    )
    primer_eval_batches = [
        _pack_static_primer_batch(
            static_ev_samples, tokenizer, n_vis_tokens=n_vis_tokens, max_text_len=args.max_text_len
        )
    ]
    trans_eval_batch = _pack_transition_batch(trans_ev_samples, tokenizer, n_vis_tokens=n_vis_tokens)

    txt_pools = discover_domain_pools(DEFAULT_DOMAIN_REPOS)
    txt_eval_raw = build_eval_batches(
        txt_pools,
        tokenizer,
        seq_len=512,
        eval_tokens_per_domain=args.eval_tokens_per_domain,
        cache_dir=Path(args.work_dir) / "hf_cache",
    )

    # 2. Training Loaders
    real_loader = (
        StreamingHFVisionLoader(
            real_pools,
            tokenizer,
            image_size=args.image_size,
            n_vis_tokens=n_vis_tokens,
            max_text_len=args.max_text_len,
            batch_size=args.batch_size,
            seed=args.seed,
            cache_dir=vis_cache,
        )
        if args.vision_mix in ("real_only", "primer_then_real")
        else None
    )
    ts_pools = discover_vision_pools(VISION_TINYSTORIES_SOURCES) if args.vision_mix != "real_only" else []
    ts_loader = (
        StreamingHFVisionLoader(
            ts_pools,
            tokenizer,
            image_size=args.image_size,
            n_vis_tokens=n_vis_tokens,
            max_text_len=args.max_text_len,
            batch_size=args.batch_size,
            seed=args.seed + 13,
            cache_dir=vis_cache,
        )
        if args.vision_mix != "real_only"
        else None
    )
    world_primer = (
        StreamingVisionWorldPrimer(
            batch_size=args.batch_size, image_size=args.image_size, seed=args.seed + 31, mode="both"
        )
        if args.vision_mix != "real_only"
        else None
    )
    txt_loader = StreamingHFMixLoader(
        txt_pools,
        tokenizer,
        seq_len=512,
        batch_size=32,
        seed=args.seed + 7,
        tok_threads=8,
        cache_dir=Path(args.work_dir) / "hf_cache",
    )

    opt = _build_omni_optimizer(
        model, omni, lr_trunk=args.lr_trunk, lr_omni=args.lr_omni, weight_decay=args.weight_decay
    )
    base_lrs = [float(pg["lr"]) for pg in opt.param_groups]

    run_dir = Path(args.work_dir) / "runs" / args.run_tag
    run_dir.mkdir(parents=True, exist_ok=True)

    # Baseline Step-0 Eval (including pure-text STEM + OOD 160!)
    ev_real0 = evaluate_omni_multimodal(model, ema_model, omni, real_eval_batches, device=device, n_loops=args.n_loops)
    ev_trans0 = evaluate_world_transitions(model, ema_model, omni, trans_eval_batch, device=device, n_loops=args.n_loops)
    ev_txt0 = evaluate_domains(model, txt_eval_raw, device=device, n_loops=args.n_loops)
    ood0 = evaluate_text_ood_160(model, tokenizer, device=device, n_loops=args.n_loops)
    print(
        f"  [EVAL step=0] real={ev_real0} | trans={ev_trans0} | "
        f"text_loss={ev_txt0['mean']['loss']:.4f} (bpb={ev_txt0['mean']['bpb']:.4f}) | "
        f"text_ood={ood0['mean']['acc']}% (nll={ood0['mean']['nll']})",
        flush=True,
    )

    history: list[dict[str, Any]] = [
        {"step": 0, "real": ev_real0, "trans": ev_trans0, "text": ev_txt0["mean"], "text_ood": ood0["mean"]}
    ]
    t0 = time.perf_counter()
    imgs_seen = 0
    rng_mix = random.Random(args.seed + 99)

    try:
        for step in range(1, args.steps + 1):
            sc = cosine_warmup_scale(step - 1, args.steps, args.warmup_steps, min_ratio=0.08)
            for pg, blr in zip(opt.param_groups, base_lrs, strict=True):
                pg["lr"] = blr * sc
            opt.zero_grad(set_to_none=True)

            # Select Vision Curriculum Batch (Real vs Vision TinyStories vs Programmatic Vision-World Primer!)
            if args.vision_mix == "real_only":
                use_primer = False
            elif args.vision_mix == "vision_primer":
                use_primer = True
            else:
                if step <= args.primer_steps:
                    use_primer = True
                else:
                    frac = float(step - args.primer_steps) / max(1.0, float(args.steps - args.primer_steps))
                    p_pr = args.taper_end + 0.5 * (args.taper_start - args.taper_end) * (1.0 + math.cos(math.pi * frac))
                    use_primer = rng_mix.random() < p_pr

            if use_primer:
                assert ts_loader is not None and world_primer is not None
                # 55% HF Vision TinyStories (ImageNet-VL + CLEVR + CLEVR-Math + COCO-Colors) / 45% Programmatic Vision-World STEM!
                if rng_mix.random() < 0.55:
                    raw_vis = ts_loader.next_batch()
                    src_lbl = "vis_ts"
                else:
                    raw_vis = _pack_static_primer_batch(
                        world_primer.next_static(),
                        tokenizer,
                        n_vis_tokens=n_vis_tokens,
                        max_text_len=args.max_text_len,
                    )
                    src_lbl = "world_st"
            else:
                assert real_loader is not None
                raw_vis = real_loader.next_batch()
                src_lbl = "real"

            vb = _to_torch_batch(raw_vis, device)
            imgs = vb["images"]
            mm_ids = vb["mm_ids"]
            mm_tgt = vb["mm_targets"]
            txt_ids = vb["txt_ids"]
            txt_mask = vb["txt_mask"]

            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                # 1. Grounded Prefix-LM VLM CE (100% shared trunk!)
                hv_mm, _ = omni.forward_vlm_prefix_lm(model, imgs, mm_ids, n_loops=args.n_loops)
                loss_vlm = chunked_linear_ce(hv_mm, model.lm_head.weight, mm_tgt, ignore_index=-100)

                # 2. Single EMA target image encoding reused by Multi-Block I-JEPA + Cross-Modal JEPA!
                with torch.no_grad():
                    _, z_vis_ema, _, _, _, _ = omni.encode_image_shared(
                        ema_model, imgs, n_loops=args.n_loops, use_target_proj=True
                    )
                loss_ij, st_ij = omni.compute_multiblock_ijepa_loss(
                    model, ema_model, imgs, n_loops=args.n_loops, cached_ema_z_all=z_vis_ema
                )
                loss_cm, st_cm = omni.compute_cross_modal_jepa_loss(
                    model,
                    ema_model,
                    imgs,
                    txt_ids,
                    txt_mask,
                    n_loops=args.n_loops,
                    cached_z_vis_ema=z_vis_ema,
                )
                total_loss = (
                    float(args.w_vlm_ce) * loss_vlm
                    + float(args.w_ijepa) * loss_ij
                    + float(args.w_xmodal) * loss_cm
                )

                # 3. True LeCun World-Model State-Transition JEPA `(img_before, action) -> z(img_after)`!
                tr_sl1, tr_dw = 0.0, 0.0
                if use_primer and world_primer is not None and (step % max(1, args.trans_every) == 0):
                    tb_np = _pack_transition_batch(
                        world_primer.next_transition(), tokenizer, n_vis_tokens=n_vis_tokens
                    )
                    tb = _to_torch_batch(tb_np, device)
                    loss_tr, st_tr = omni.compute_transition_jepa_loss(
                        model, ema_model, tb["img_before"], tb["action_ids"], tb["img_after"], n_loops=args.n_loops
                    )
                    total_loss = total_loss + loss_tr
                    tr_sl1 = st_tr["trans_sl1"]
                    tr_dw = st_tr["trans_delta_win_pct"]

            total_loss.backward()

            # 4. Interleaved Pure-Text OSAILABS STEM preservation (accumulate grad cleanly into same step!)
            txt_ce_val = 0.0
            if args.text_every > 0 and (step % args.text_every == 0):
                tx, ty = txt_loader.next_batch(device)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    hv_t, _ = model.run_trunk(tx, n_loops=args.n_loops)
                    loss_t = chunked_linear_ce(hv_t, model.lm_head.weight, ty)
                loss_t.backward()
                txt_ce_val = float(loss_t.detach().item())

            torch.nn.utils.clip_grad_norm_(list(model.parameters()) + list(omni.parameters()), args.grad_clip)
            opt.step()
            omni.ema_update_(model, ema_model)
            imgs_seen += int(imgs.shape[0])

            if step == 1 or step % args.log_every == 0 or step == args.steps:
                dt_s = max(1e-6, time.perf_counter() - t0)
                print(
                    f"  step={step:4d}/{args.steps} [{src_lbl:8s}] | imgs={imgs_seen:7,d} | "
                    f"vlm_ce={float(loss_vlm.item()):.4f} | ij={st_ij['img_jepa_sl1']:.3f} | "
                    f"v2t={st_cm['v2t_sl1']:.3f} | nce={st_cm['align_nce']:.3f} | "
                    f"tr={tr_sl1:.3f}(dw={tr_dw:4.0f}%) | txt={txt_ce_val:.3f} | "
                    f"{imgs_seen / dt_s:5.1f} img/s | {dt_s / 60:.1f}m",
                    flush=True,
                )

            if step % args.eval_every == 0 or step == args.steps:
                ev_r = evaluate_omni_multimodal(model, ema_model, omni, real_eval_batches, device=device, n_loops=args.n_loops)
                ev_p = evaluate_omni_multimodal(model, ema_model, omni, primer_eval_batches, device=device, n_loops=args.n_loops)
                ev_tr = evaluate_world_transitions(model, ema_model, omni, trans_eval_batch, device=device, n_loops=args.n_loops)
                ev_tx = evaluate_domains(model, txt_eval_raw, device=device, n_loops=args.n_loops)
                caps = sample_omni_captions(model, omni, real_eval_batches[0], tokenizer, device=device, n_loops=args.n_loops, n_samples=2)
                print(
                    f"  [EVAL step={step}] REAL={ev_r} | PRIMER={ev_p['vlm_ce_real']}(gap={ev_p['grounding_gap']},r1={ev_p['ret_r1_pct']}%) | "
                    f"TRANS={ev_tr} | TEXT={ev_tx['mean']['loss']:.4f}(bpb={ev_tx['mean']['bpb']:.4f})",
                    flush=True,
                )
                for ci, c in enumerate(caps):
                    print(f"    sample[{ci}] GEN: {c['gen']}", flush=True)
                    print(f"    sample[{ci}] REF: {c['ref']}", flush=True)
                history.append(
                    {
                        "step": step,
                        "imgs": imgs_seen,
                        "real": ev_r,
                        "primer": ev_p,
                        "trans": ev_tr,
                        "text": ev_tx["mean"],
                        "text_domains": {k: v for k, v in ev_tx.items() if k != "mean"},
                        "samples": caps,
                    }
                )
                ckpt_out = run_dir / "ckpt_latest"
                model.save_safetensors_dir(
                    ckpt_out,
                    tag=args.run_tag,
                    stage=f"omni_jepa_{args.vision_mix}",
                    tokens_seen=imgs_seen,
                    step=step,
                    extra={"imgs": imgs_seen, "vision_mix": args.vision_mix},
                )
                omni.save_safetensors(ckpt_out)
    finally:
        if real_loader is not None:
            real_loader.close()
        if ts_loader is not None:
            ts_loader.close()
        if world_primer is not None:
            world_primer.close()
        txt_loader.close()

    ood_final = evaluate_text_ood_160(model, tokenizer, device=device, n_loops=args.n_loops)
    elapsed = time.perf_counter() - t0
    print(f"  [FINAL PURE-TEXT OOD 160-prompt] R{args.n_loops}={ood_final}", flush=True)

    if args.hf_push_final:
        sha = upload_checkpoint_tag(
            args.hf_repo,
            f"omni_jepa/{args.run_tag}",
            run_dir / "ckpt_latest",
            commit_message=f"Omni-JEPA shared-trunk {args.run_tag} ({imgs_seen:,} imgs)",
        )
        print(f"  >>> Pushed private HF {args.hf_repo}/checkpoints/omni_jepa/{args.run_tag} @ {sha}", flush=True)

    summary = {
        "run_tag": args.run_tag,
        "seed_subpath": args.seed_subpath,
        "vision_mix": args.vision_mix,
        "trunk_params_M": round(trunk_p / 1e6, 2),
        "retina_params_M": round(retina_p / 1e6, 2),
        "steps": args.steps,
        "imgs_seen": imgs_seen,
        "elapsed_sec": round(elapsed, 1),
        "baseline": history[0],
        "final": history[-1],
        "ood_baseline": ood0,
        "ood_final": ood_final,
        "history": history,
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"[OMNI-JEPA DONE] {args.run_tag} | {elapsed:.1f}s | saved={run_dir / 'ckpt_latest'}", flush=True)


if __name__ == "__main__":
    main()

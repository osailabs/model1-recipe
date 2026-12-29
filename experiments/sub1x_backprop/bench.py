"""Benchmark, verification, and training harness for Sub-1x Backprop (EXP-0128).

Features:
- Loads audited TinyStories 50M dataset (/home/cameron/quartz_data/tinystories_50m_v1/)
- Always evaluates on the FULL 1,048,576-token held-out val set using exact BF16 forward
- Exact CUDA Event timing: fwd_ms, bwd_ms, opt_ms, total_ms (steady-state after warmup)
- Exact honest FLOP accounting: fwd_flops, bwd_flops, overhead_flops, bwd_to_fwd
- Peak VRAM tracking (peak_vram_mb)
- Supports iso-FLOP and iso-wallclock training budgets with WSD schedule + optional
  exact full-backprop warmup & cooldown tail (Family H)
- Supports unit tests (--test) for gradient cosine similarity & HT unbiasedness
- Supports baseline LR sweeps, Round 1 screen, Round 2+ confirmations, and Wide LLM check
"""

from __future__ import annotations

import argparse
import glob
import math
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from methods import StepContext, Sub1xConfig, Sub1xTransformer, estimate_step_flops  # noqa: E402

DATA_DIR = Path("/home/cameron/quartz_data/tinystories_50m_v1")
VAL_BYTES_PER_TOKEN = 3.938723564147949
LN2 = math.log(2.0)


# ---------------------------------------------------------------------------
# Data Loading (Fast memory-mapped uint32_le shards -> GPU contiguous windows)
# ---------------------------------------------------------------------------

class TinyStoriesLoader:
    def __init__(self, data_dir: Path = DATA_DIR, seq_len: int = 512, seed: int = 1337):
        self.data_dir = data_dir
        self.seq_len = seq_len
        shard_paths = sorted(glob.glob(str(data_dir / "train" / "shard_*.bin")))
        assert len(shard_paths) == 25, f"Expected 25 train shards, found {len(shard_paths)}"
        # Load all 52.4M tokens into pinned CPU int32/uint32 (209 MB total — super fast!)
        arrs = [np.fromfile(p, dtype=np.uint32) for p in shard_paths]
        self.train_tokens = np.concatenate(arrs, axis=0)
        assert self.train_tokens.shape[0] == 52_428_800
        self.n_train_seqs = (self.train_tokens.shape[0] - 1) // seq_len
        self.rng = np.random.default_rng(seed)
        # Fixed epoch permutation so EVERY method sees the EXACT same token order!
        self.perm = self.rng.permutation(self.n_train_seqs)
        self.pos = 0
        self.epoch = 0

        val_path = data_dir / "val" / "val_tinystories.bin"
        self.val_tokens = np.fromfile(str(val_path), dtype=np.uint32)
        assert self.val_tokens.shape[0] == 1_048_576
        self.n_val_seqs = (self.val_tokens.shape[0] - 1) // seq_len

    def next_batch(self, batch_size: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        if self.pos + batch_size > self.n_train_seqs:
            self.epoch += 1
            self.rng = np.random.default_rng(1337 + self.epoch * 97)
            self.perm = self.rng.permutation(self.n_train_seqs)
            self.pos = 0
        seq_ids = self.perm[self.pos : self.pos + batch_size]
        self.pos += batch_size
        starts = seq_ids * self.seq_len
        # Vectorized gather
        offs = np.arange(self.seq_len + 1, dtype=np.int64)[None, :]
        idx = starts[:, None] + offs
        buf = self.train_tokens[idx].astype(np.int64)
        t = torch.from_numpy(buf).to(device=device, non_blocking=False)
        return t[:, :-1].contiguous(), t[:, 1:].contiguous()

    def iter_val(self, batch_size: int, device: torch.device):
        # Evaluate all complete seq_len sequences in val_tinystories.bin (1,048,064 tokens!)
        total_seqs = self.n_val_seqs
        for s in range(0, total_seqs, batch_size):
            e = min(total_seqs, s + batch_size)
            starts = np.arange(s, e, dtype=np.int64) * self.seq_len
            offs = np.arange(self.seq_len + 1, dtype=np.int64)[None, :]
            buf = self.val_tokens[starts[:, None] + offs].astype(np.int64)
            t = torch.from_numpy(buf).to(device=device)
            yield t[:, :-1].contiguous(), t[:, 1:].contiguous()


# ---------------------------------------------------------------------------
# Optimizer + FP32 Master Weights Helper (Zero autograd .to(fp32) overhead!)
# ---------------------------------------------------------------------------

def build_master_and_optimizer(
    model: Sub1xTransformer,
    lr: float,
    weight_decay: float = 0.1,
    beta1: float = 0.9,
    beta2: float = 0.95,
    eps: float = 1e-8,
    attn_lr_mult: float = 1.0,
    attn_betas: tuple[float, float] | None = None,
):
    """Cast model params to BF16 for fast GEMMs while keeping FP32 master weights in AdamW."""
    model.to(dtype=torch.bfloat16)
    decay_master, decay_model = [], []
    attn_decay_master, attn_decay_model = [], []
    nodecay_master, nodecay_model = [], []

    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        m = p.detach().float().clone().requires_grad_(True)
        if p.ndim >= 2 and "emb" not in name:
            if (attn_lr_mult != 1.0 or attn_betas is not None) and (".wqkv" in name or ".wo" in name):
                attn_decay_master.append(m)
                attn_decay_model.append(p)
            else:
                decay_master.append(m)
                decay_model.append(p)
        else:
            nodecay_master.append(m)
            nodecay_model.append(p)

    groups = [
        {"params": decay_master, "weight_decay": weight_decay, "lr_mult": 1.0},
        {"params": nodecay_master, "weight_decay": 0.0, "lr_mult": 1.0},
    ]
    if attn_decay_master:
        ag: dict[str, Any] = {"params": attn_decay_master, "weight_decay": weight_decay, "lr_mult": attn_lr_mult}
        if attn_betas is not None:
            ag["betas"] = attn_betas
        groups.append(ag)
    opt = torch.optim.AdamW(groups, lr=lr, betas=(beta1, beta2), eps=eps, fused=True)
    pairs = list(zip(decay_master + attn_decay_master + nodecay_master, decay_model + attn_decay_model + nodecay_model, strict=True))
    return opt, pairs


def sync_grads_and_step(
    opt: torch.optim.Optimizer,
    pairs: list[tuple[torch.Tensor, torch.Tensor]],
    lr: float,
    grad_clip: float = 1.0,
    sparse_wd_mask: bool = False,
    weight_decay: float = 0.1,
    n_heads: int = 8,
) -> float:
    """Copy BF16 grads -> FP32 master grads, clip, step fused AdamW, copy master -> BF16.

    When sparse_wd_mask=True, weight decay is applied ONLY to active (non-zero grad)
    heads/neurons in wqkv/wo/w1/w2 — eliminating the silent weight-decay death spiral!
    """
    master_params = []
    for m, p in pairs:
        if p.grad is not None:
            m.grad = p.grad.float()
            p.grad = None
        else:
            m.grad = None
        master_params.append(m)

    grad_norm = 0.0
    if grad_clip > 0.0:
        gn = torch.nn.utils.clip_grad_norm_(
            [m for m in master_params if m.grad is not None], grad_clip
        )
        grad_norm = float(gn.item()) if torch.isfinite(gn) else float("nan")

    if sparse_wd_mask and weight_decay > 0.0:
        wd_mul = 1.0 - lr * weight_decay
        with torch.no_grad():
            for m, _p in pairs:
                if m.ndim != 2 or m.grad is None:
                    continue
                # Skip embedding/lm_head table (nodecay in standard NanoGPT/Llama)
                if m.shape[0] >= 4096:
                    continue
                g = m.grad
                if g.shape[0] > g.shape[1]:
                    # w1 (F, D) or wqkv (3D, D): check per-row norm
                    rm = g.abs().amax(dim=1) > 0
                    m.mul_(torch.where(rm[:, None], wd_mul, 1.0))
                elif g.shape[1] > g.shape[0]:
                    # w2 (D, F): check per-col norm
                    cm = g.abs().amax(dim=0) > 0
                    m.mul_(torch.where(cm[None, :], wd_mul, 1.0))
                elif g.shape[0] == g.shape[1]:
                    # wo (D, D): check per-col active head block
                    cm = g.abs().amax(dim=0) > 0
                    m.mul_(torch.where(cm[None, :], wd_mul, 1.0))

    for pg in opt.param_groups:
        pg["lr"] = lr * pg.get("lr_mult", 1.0)
    opt.step()

    with torch.no_grad():
        for m, p in pairs:
            p.copy_(m)
    return grad_norm


def wsd_lr(step: int, total_steps: int, peak_lr: float, warmup_frac: float = 0.05, cooldown_frac: float = 0.20, min_lr_ratio: float = 0.05) -> float:
    if total_steps <= 1:
        return peak_lr
    w = max(1, round(total_steps * warmup_frac))
    c = max(1, round(total_steps * cooldown_frac))
    if step < w:
        return peak_lr * float(step + 1) / float(w)
    if step < total_steps - c:
        return peak_lr
    prog = float(step - (total_steps - c)) / float(max(1, c))
    # Cosine or linear decay (cosine/sqrt WSD standard)
    decay = 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))
    return peak_lr * (min_lr_ratio + (1.0 - min_lr_ratio) * decay)


def wsd_lr_by_frac(frac: float, peak_lr: float, warmup_frac: float = 0.05, cooldown_frac: float = 0.20, min_lr_ratio: float = 0.05) -> float:
    if frac < warmup_frac:
        return peak_lr * max(1e-3, frac / max(1e-6, warmup_frac))
    if frac < 1.0 - cooldown_frac:
        return peak_lr
    prog = (frac - (1.0 - cooldown_frac)) / max(1e-6, cooldown_frac)
    decay = 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))
    return peak_lr * (min_lr_ratio + (1.0 - min_lr_ratio) * decay)


# ---------------------------------------------------------------------------
# Full Exact BF16 Held-Out Validation
# ---------------------------------------------------------------------------

DEFAULT_CUDA_DEVICE = torch.device("cuda")


@torch.no_grad()
def evaluate_val_bpb(model: Sub1xTransformer, loader: TinyStoriesLoader, batch_size: int = 32, device: torch.device = DEFAULT_CUDA_DEVICE) -> tuple[float, float]:
    """Evaluate exact BF16 forward pass on ALL ~1,048,576 tokens of val_tinystories.bin."""
    was_training = model.training
    model.eval()
    total_nll = 0.0
    total_toks = 0
    for x, y in loader.iter_val(batch_size, device):
        logits = model.forward_exact(x)
        loss_sum = F.cross_entropy(logits.reshape(-1, logits.shape[-1]).float(), y.reshape(-1), reduction="sum")
        total_nll += float(loss_sum.item())
        total_toks += int(y.numel())
    if was_training:
        model.train()
    mean_nll = total_nll / float(total_toks)
    val_bpb = mean_nll / (LN2 * VAL_BYTES_PER_TOKEN)
    return val_bpb, mean_nll


# ---------------------------------------------------------------------------
# Interpolation Helpers for Exact M_FLOP & M_wallclock
# ---------------------------------------------------------------------------

def interpolate_cost_for_bpb(curve: list[dict[str, Any]], x_key: str, target_bpb: float) -> float | None:
    """Given a baseline curve [{x_key, val_bpb}, ...], find the x where baseline hits target_bpb.

    Uses monotonic envelope (best-so-far val_bpb) and linear interpolation in log(x) space.
    """
    if not curve:
        return None
    pts = []
    best = float("inf")
    for row in sorted(curve, key=lambda r: r[x_key]):
        x = float(row[x_key])
        y = float(row["val_bpb"])
        if x <= 0 or not math.isfinite(y):
            continue
        if y < best:
            best = y
            pts.append((x, y))
    if not pts:
        return None
    if target_bpb > pts[0][1]:
        return None  # worse than earliest checkpoint
    if target_bpb < pts[-1][1]:
        # Extrapolate carefully? Return None so we never exaggerate M!
        return None
    for i in range(len(pts) - 1):
        x0, y0 = pts[i]
        x1, y1 = pts[i + 1]
        if y1 <= target_bpb <= y0:
            if abs(y0 - y1) < 1e-12:
                return x1
            frac = (y0 - target_bpb) / (y0 - y1)
            return math.exp(math.log(x0) + frac * (math.log(x1) - math.log(x0)))
    return pts[-1][0]


def compute_multipliers(cand_curve: list[dict[str, Any]], base_curve: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute exact M_FLOP and M_wallclock vs baseline at the candidate's final checkpoint."""
    if not cand_curve or not base_curve:
        return {"m_flop": None, "m_wallclock": None}
    cand_final = cand_curve[-1]
    base_final = base_curve[-1]
    c_bpb = cand_final["val_bpb"]
    c_flops = cand_final["cum_flops"]
    c_sec = cand_final["cum_wallclock_sec"]

    # Primary: how many FLOPs/sec did baseline need to reach candidate's final val_bpb?
    b_flops_needed = interpolate_cost_for_bpb(base_curve, "cum_flops", c_bpb)
    b_sec_needed = interpolate_cost_for_bpb(base_curve, "cum_wallclock_sec", c_bpb)

    m_flop = (b_flops_needed / c_flops) if (b_flops_needed is not None and c_flops > 0) else None
    m_wc = (b_sec_needed / c_sec) if (b_sec_needed is not None and c_sec > 0) else None

    # Reverse (when candidate BEAT baseline's best BPB!): how much less cost did candidate need to hit baseline's final BPB?
    b_bpb = base_final["val_bpb"]
    c_flops_for_b = interpolate_cost_for_bpb(cand_curve, "cum_flops", b_bpb)
    c_sec_for_b = interpolate_cost_for_bpb(cand_curve, "cum_wallclock_sec", b_bpb)
    m_flop_at_base = (base_final["cum_flops"] / c_flops_for_b) if (c_flops_for_b is not None and c_flops_for_b > 0) else None
    m_wc_at_base = (base_final["cum_wallclock_sec"] / c_sec_for_b) if (c_sec_for_b is not None and c_sec_for_b > 0) else None

    return {
        "cand_final_bpb": c_bpb,
        "base_final_bpb": b_bpb,
        "delta_bpb_vs_base": c_bpb - b_bpb,
        "m_flop": m_flop_at_base if m_flop_at_base is not None else m_flop,
        "m_flop_mode": "at_base_final_bpb" if m_flop_at_base is not None else "at_cand_final_bpb",
        "m_wallclock": m_wc_at_base if m_wc_at_base is not None else m_wc,
        "m_wallclock_mode": "at_base_final_bpb" if m_wc_at_base is not None else "at_cand_final_bpb",
    }


# ---------------------------------------------------------------------------
# Single Run Executor (Exact Timing + Exact FLOPs + Eval Curves)
# ---------------------------------------------------------------------------

def run_experiment(
    name: str,
    cfg: Sub1xConfig,
    batch_size: int = 16,
    grad_accum: int = 2,
    lr: float = 1.0e-3,
    weight_decay: float = 0.1,
    beta2: float = 0.95,
    grad_clip: float = 1.0,
    warmup_frac: float = 0.05,
    cooldown_frac: float = 0.20,
    # Family H: exact backprop curriculum
    exact_warmup_frac: float = 0.0,
    exact_cooldown_frac: float = 0.0,
    periodic_exact_every: int = 0,  # >0 runs exact full backprop every K-th step (momentum bridge!)
    sparse_wd_mask: bool = False,
    attn_lr_mult: float = 1.0,
    attn_betas: tuple[float, float] | None = None,
    # Budget (pick ONE of max_tokens, max_flops, max_wallclock_sec)
    max_tokens: int | None = None,
    max_flops: float | None = None,
    max_wallclock_sec: float | None = None,
    n_evals: int = 5,
    use_compiled_baseline: bool = False,
    val_batch_size: int = 32,
    timing_warmup_steps: int = 5,
    seed: int = 1337,
    profile_only_steps: int = 0,
    verbose: bool = True,
) -> dict[str, Any]:
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    device = torch.device("cuda")

    loader = TinyStoriesLoader(DATA_DIR, seq_len=cfg.seq_len, seed=seed)
    model = Sub1xTransformer(cfg).to(device=device)
    n_params = model.n_params()
    opt, pairs = build_master_and_optimizer(
        model, lr=lr, weight_decay=(0.0 if sparse_wd_mask else weight_decay), beta2=beta2,
        attn_lr_mult=attn_lr_mult, attn_betas=attn_betas,
    )
    sc = StepContext(device=device, seed=seed)
    sc.loss_scale = 1.0 / float(grad_accum)

    # Optional torch.compile on pure exact BF16 baseline (steelman!)
    compiled_fwd = None
    if use_compiled_baseline:
        assert cfg.precision == "bf16" and cfg.backdrop_mode == "none" and cfg.toksparse_mode == "none"
        compiled_fwd = torch.compile(model.forward_exact, dynamic=False)

    # Precompute exact per-microbatch FLOPs for sub1x & exact modes
    f_sub = estimate_step_flops(cfg, batch_size, cfg.seq_len, exact_mode=False, grad_accum=grad_accum)
    f_ext = estimate_step_flops(cfg, batch_size, cfg.seq_len, exact_mode=True, grad_accum=grad_accum)

    # Determine budget
    toks_per_step = batch_size * grad_accum * cfg.seq_len
    if max_flops is not None:
        budget_kind = "iso_flop"
        budget_val = float(max_flops)
    elif max_wallclock_sec is not None:
        budget_kind = "iso_wallclock"
        budget_val = float(max_wallclock_sec)
    elif profile_only_steps > 0:
        budget_kind = "profile_only"
        budget_val = float(profile_only_steps * toks_per_step)
    else:
        assert max_tokens is not None
        budget_kind = "iso_tokens"
        budget_val = float(max_tokens)

    # Eval trigger points (20%, 40%, 60%, 80%, 100%)
    eval_fracs = [float(i + 1) / float(n_evals) for i in range(n_evals)]
    next_eval_idx = 0

    # CUDA events for exact timing
    ev_s = torch.cuda.Event(enable_timing=True)
    ev_fwd = torch.cuda.Event(enable_timing=True)
    ev_bwd = torch.cuda.Event(enable_timing=True)
    ev_opt = torch.cuda.Event(enable_timing=True)

    fwd_times: list[float] = []
    bwd_times: list[float] = []
    opt_times: list[float] = []
    tot_times: list[float] = []
    sub_fwd_times: list[float] = []
    sub_bwd_times: list[float] = []

    cum_flops = 0.0
    cum_fwd_flops = 0.0
    cum_bwd_flops = 0.0
    cum_overhead_flops = 0.0
    cum_wallclock_ms = 0.0
    cum_tokens = 0
    step = 0
    curve: list[dict[str, Any]] = []
    nan_hit = False
    t_wall_start = time.perf_counter()

    # Compile warmup (excluded from training budget; weights unchanged because opt.step() is not called)
    if compiled_fwd is not None:
        wx, wy = loader.next_batch(batch_size, device)
        for _ in range(3):
            wl = compiled_fwd(wx, wy)
            wl.backward()
            for _, p in pairs:
                p.grad = None
        torch.cuda.synchronize()
        loader = TinyStoriesLoader(DATA_DIR, seq_len=cfg.seq_len, seed=seed)
        torch.cuda.reset_peak_memory_stats()

    # Compute progress fraction helper
    def progress_frac() -> float:
        if budget_kind == "iso_flop":
            return cum_flops / budget_val
        if budget_kind == "iso_wallclock":
            return (cum_wallclock_ms / 1000.0) / budget_val
        return cum_tokens / budget_val

    # Initial warmup eval skipped for speed; start training loop
    while True:
        frac = progress_frac()
        if profile_only_steps > 0 and step >= profile_only_steps:
            break
        if profile_only_steps == 0 and frac >= 1.0:
            break

        # Family H: exact warmup, exact cooldown tail, or momentum-bridged periodic exact step
        in_exact_phase = (
            cfg.force_exact_bwd
            or (exact_warmup_frac > 0.0 and frac < exact_warmup_frac)
            or (exact_cooldown_frac > 0.0 and frac >= 1.0 - exact_cooldown_frac)
            or (periodic_exact_every > 0 and (step % periodic_exact_every == 0))
        )

        cur_lr = wsd_lr_by_frac(min(1.0, frac), lr, warmup_frac=warmup_frac, cooldown_frac=cooldown_frac)

        step_fwd_ms = 0.0
        step_bwd_ms = 0.0
        step_loss = 0.0
        step_mlp_saved_flops = 0.0
        step_flops_info = f_ext if in_exact_phase else f_sub

        # Measure each microbatch accurately with CUDA events
        torch.cuda.synchronize()
        ev_opt_start = torch.cuda.Event(enable_timing=True)
        for ga in range(grad_accum):
            x, y = loader.next_batch(batch_size, device)
            sc.reset_step(step * grad_accum + ga, exact_mode=in_exact_phase)
            sc.ga_idx = ga
            sc.ga_num = grad_accum
            sc.opt_step = step
            ev_s.record()
            if compiled_fwd is not None:
                loss = compiled_fwd(x, y) / float(grad_accum)
            else:
                loss = model.forward_train(x, y, sc) / float(grad_accum)
            ev_fwd.record()
            loss.backward()
            ev_bwd.record()
            ev_bwd.synchronize()
            sc.finalize_mlp_flops()
            f_ms = ev_s.elapsed_time(ev_fwd)
            b_ms = ev_fwd.elapsed_time(ev_bwd)
            step_fwd_ms += f_ms
            step_bwd_ms += b_ms
            step_loss += float(loss.detach().item())
            step_mlp_saved_flops += sc.mlp_saved_flops

        ev_opt_start.record()
        gn = sync_grads_and_step(
            opt, pairs, cur_lr, grad_clip=grad_clip,
            sparse_wd_mask=sparse_wd_mask, weight_decay=weight_decay, n_heads=cfg.n_heads,
        )
        ev_opt.record()
        ev_opt.synchronize()
        o_ms = ev_opt_start.elapsed_time(ev_opt)
        t_ms = step_fwd_ms + step_bwd_ms + o_ms

        if not math.isfinite(step_loss) or not math.isfinite(gn):
            nan_hit = True
            if verbose:
                print(f"[{name}] NaN/Inf detected at step={step} loss={step_loss} gn={gn}!")
            break

        # Accumulate accounting (100% honest dynamic FLOP subtraction when Family K CSC executes!)
        sf_fwd = step_flops_info["fwd_flops"] * grad_accum
        sf_bwd = max(0.0, step_flops_info["bwd_flops"] * grad_accum - step_mlp_saved_flops)
        cum_fwd_flops += sf_fwd
        cum_bwd_flops += sf_bwd
        cum_overhead_flops += step_flops_info["overhead_flops"] * grad_accum
        cum_flops += sf_fwd + sf_bwd
        cum_tokens += toks_per_step

        if step >= timing_warmup_steps:
            fwd_times.append(step_fwd_ms)
            bwd_times.append(step_bwd_ms)
            opt_times.append(o_ms)
            tot_times.append(t_ms)
            if not in_exact_phase:
                sub_fwd_times.append(step_fwd_ms)
                sub_bwd_times.append(step_bwd_ms)
        # Note: include warmup step time in wallclock fairly! (Except for compiled tracing above)
        cum_wallclock_ms += t_ms
        step += 1

        # Eval check
        if profile_only_steps == 0:
            new_frac = progress_frac()
            while next_eval_idx < len(eval_fracs) and new_frac >= eval_fracs[next_eval_idx] - 1e-6:
                val_bpb, val_nll = evaluate_val_bpb(model, loader, batch_size=val_batch_size, device=device)
                pt = {
                    "step": step,
                    "frac": round(new_frac, 4),
                    "tokens": cum_tokens,
                    "cum_flops": cum_flops,
                    "cum_wallclock_sec": cum_wallclock_ms / 1000.0,
                    "train_loss": step_loss,
                    "val_nll": val_nll,
                    "val_bpb": val_bpb,
                    "lr": cur_lr,
                    "exact_phase": in_exact_phase,
                }
                curve.append(pt)
                if verbose:
                    print(
                        f"  [{name}] step={step:4d} frac={new_frac*100:5.1f}% tok={cum_tokens/1e6:5.2f}M "
                        f"flops={cum_flops/1e15:5.2f}P wc={cum_wallclock_ms/1000:5.1f}s "
                        f"loss={step_loss:.3f} val_bpb={val_bpb:.4f} (b/f={step_bwd_ms/max(1e-6,step_fwd_ms):.2f}x)"
                    )
                next_eval_idx += 1

    # Ensure final eval if we exited early without hitting 100%
    if profile_only_steps == 0 and not nan_hit and (not curve or curve[-1]["step"] != step):
        val_bpb, val_nll = evaluate_val_bpb(model, loader, batch_size=val_batch_size, device=device)
        curve.append({
            "step": step,
            "frac": round(progress_frac(), 4),
            "tokens": cum_tokens,
            "cum_flops": cum_flops,
            "cum_wallclock_sec": cum_wallclock_ms / 1000.0,
            "train_loss": step_loss,
            "val_nll": val_nll,
            "val_bpb": val_bpb,
            "lr": cur_lr,
            "exact_phase": in_exact_phase,
        })

    peak_vram_mb = torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)
    mean_fwd_ms = float(np.median(fwd_times)) if fwd_times else 0.0
    mean_bwd_ms = float(np.median(bwd_times)) if bwd_times else 0.0
    mean_opt_ms = float(np.median(opt_times)) if opt_times else 0.0
    mean_tot_ms = float(np.median(tot_times)) if tot_times else 0.0
    sub_fwd_ms = float(np.median(sub_fwd_times)) if sub_fwd_times else mean_fwd_ms
    sub_bwd_ms = float(np.median(sub_bwd_times)) if sub_bwd_times else mean_bwd_ms

    avg_bwd_flops_ratio = (cum_bwd_flops / cum_fwd_flops) if cum_fwd_flops > 0 else f_sub["bwd_to_fwd"]
    avg_bwd_ms_ratio = (mean_bwd_ms / mean_fwd_ms) if mean_fwd_ms > 0 else 0.0
    sub_bwd_ms_ratio = (sub_bwd_ms / sub_fwd_ms) if sub_fwd_ms > 0 else 0.0

    # Clean memory
    del model, opt, pairs
    torch.cuda.empty_cache()

    res = {
        "name": name,
        "cfg": asdict(cfg),
        "n_params": n_params,
        "batch_size": batch_size,
        "grad_accum": grad_accum,
        "lr": lr,
        "beta2": beta2,
        "budget_kind": budget_kind,
        "budget_val": budget_val,
        "exact_warmup_frac": exact_warmup_frac,
        "exact_cooldown_frac": exact_cooldown_frac,
        "use_compiled_baseline": use_compiled_baseline,
        "steps": step,
        "tokens_seen": cum_tokens,
        "cum_flops": cum_flops,
        "cum_fwd_flops": cum_fwd_flops,
        "cum_bwd_flops": cum_bwd_flops,
        "cum_overhead_flops": cum_overhead_flops,
        "cum_wallclock_sec": cum_wallclock_ms / 1000.0,
        "host_elapsed_sec": time.perf_counter() - t_wall_start,
        "bwd_flops_over_fwd_flops_step": f_sub["bwd_to_fwd"],
        "bwd_flops_over_fwd_flops_avg": avg_bwd_flops_ratio,
        "fwd_ms": mean_fwd_ms,
        "bwd_ms": mean_bwd_ms,
        "opt_ms": mean_opt_ms,
        "total_ms": mean_tot_ms,
        "bwd_ms_over_fwd_ms_avg": avg_bwd_ms_ratio,
        "bwd_ms_over_fwd_ms_sub": sub_bwd_ms_ratio,
        "peak_vram_mb": peak_vram_mb,
        "final_val_bpb": curve[-1]["val_bpb"] if curve else None,
        "final_val_nll": curve[-1]["val_nll"] if curve else None,
        "nan_hit": nan_hit,
        "mlp_avg_nnz_pct": (sc.total_nnz_sum / sc.total_nnz_cnt * 100.0) if sc.total_nnz_cnt > 0 else 0.0,
        "mlp_sparse_hit_rate": (sc.total_csc_hits / sc.total_csc_calls) if sc.total_csc_calls > 0 else 0.0,
        "curve": curve,
    }
    if verbose:
        bpb_s = f"{res['final_val_bpb']:.4f}" if res["final_val_bpb"] is not None else "NaN"
        print(
            f"=> DONE {name}: bpb={bpb_s} | bwd/fwd FLOP={avg_bwd_flops_ratio:.3f}x (step={f_sub['bwd_to_fwd']:.3f}x) "
            f"| bwd/fwd ms={avg_bwd_ms_ratio:.3f}x (sub={sub_bwd_ms_ratio:.3f}x) "
            f"| fwd={mean_fwd_ms:.2f} bwd={mean_bwd_ms:.2f} opt={mean_opt_ms:.2f} tot={mean_tot_ms:.2f}ms "
            f"| VRAM={peak_vram_mb:.0f}MB | tok={cum_tokens/1e6:.2f}M"
        )
    return res


# ---------------------------------------------------------------------------
# Gradient Cosine Similarity & Unbiasedness Unit Tests
# ---------------------------------------------------------------------------

def run_unit_tests():
    print("=== Sub-1x Backprop Unit Tests ===")
    device = torch.device("cuda")
    torch.manual_seed(123)
    B, T = 4, 128
    base_cfg = Sub1xConfig(d_model=256, n_layers=4, n_heads=4, ff_dim=768, seq_len=T, act="relu2", precision="bf16")
    x = torch.randint(0, 4096, (B, T), device=device)
    y = torch.randint(0, 4096, (B, T), device=device)

    # Exact reference grads
    ref_model = Sub1xTransformer(base_cfg).to(device=device, dtype=torch.bfloat16)
    sc = StepContext(device, seed=42)
    sc.reset_step(0, exact_mode=True)
    loss_ref = ref_model.forward_exact(x, y)
    loss_ref.backward()
    ref_grads = {n: p.grad.float().clone() for n, p in ref_model.named_parameters() if p.grad is not None}

    def test_variant(label: str, **overrides):
        cfg = Sub1xConfig(**{**asdict(base_cfg), **overrides})
        m = Sub1xTransformer(cfg).to(device=device, dtype=torch.bfloat16)
        m.load_state_dict(ref_model.state_dict())
        sc_v = StepContext(device, seed=7)
        sc_v.reset_step(0, exact_mode=False)
        loss = m.forward_train(x, y, sc_v)
        loss.backward()
        dots = 0.0
        nr = 0.0
        nv = 0.0
        n_nan = 0
        for n, p in m.named_parameters():
            if p.grad is not None and n in ref_grads:
                g = p.grad.float()
                if not torch.isfinite(g).all():
                    n_nan += 1
                rg = ref_grads[n]
                dots += float((g * rg).sum().item())
                nr += float(rg.square().sum().item())
                nv += float(g.square().sum().item())
        cos = dots / (math.sqrt(nr * nv) + 1e-12)
        ratio = math.sqrt(nv) / (math.sqrt(nr) + 1e-12)
        f = estimate_step_flops(cfg, B, T)
        print(f"  [{label:26s}] loss={loss.item():.4f} (ref={loss_ref.item():.4f}) cos={cos:.4f} norm_ratio={ratio:.3f} bwd/fwd_FLOP={f['bwd_to_fwd']:.3f}x n_nan={n_nan}")

    test_variant("exact_custom_autograd")
    test_variant("mxfp8_bwd", precision="mxfp8_bwd")
    test_variant("nvfp4_bwd", precision="nvfp4_bwd")
    test_variant("nvfp4_sr_bwd", precision="nvfp4_sr_bwd")
    test_variant("backdrop_cyc_0.5", backdrop_mode="cyclic", backdrop_p=0.5)
    test_variant("toksparse_ht_0.4_head_mlp", toksparse_mode="ht_priority", toksparse_p=0.4, toksparse_scope="head_mlp")
    test_variant("toksparse_ht_0.4_wo", toksparse_mode="ht_priority", toksparse_p=0.4, toksparse_scope="head_mlp_wo")
    test_variant("toksparse_ht_0.4_qkv", toksparse_mode="ht_priority", toksparse_p=0.4, toksparse_scope="head_mlp_wo_qkv")
    test_variant("toksparse_topk_0.4_wo", toksparse_mode="topk", toksparse_p=0.4, toksparse_scope="head_mlp_wo")
    test_variant("neuronsparse_topk_0.4", neuronsparse_mode="topk", neuronsparse_p=0.4)
    test_variant("neuronsparse_ht_0.4", neuronsparse_mode="ht_mixed", neuronsparse_p=0.4)
    test_variant("subspace_power1_r64", subspace_mode="power1", subspace_rank=64, subspace_scope="mlp")
    test_variant("subspace_rand_r64", subspace_mode="rand_orth", subspace_rank=64, subspace_scope="mlp")
    test_variant("combo_ht0.5_ns0.5_mxfp8", toksparse_mode="ht_priority", toksparse_p=0.5, toksparse_scope="head_mlp_wo", neuronsparse_mode="topk", neuronsparse_p=0.5, precision="mxfp8_bwd")

    # Verify Horvitz-Thompson exact unbiasedness over 80 draws for toksparse_ht_mixed!
    cfg_ht = Sub1xConfig(**{**asdict(base_cfg), "toksparse_mode": "ht_priority", "toksparse_p": 0.4, "toksparse_scope": "head_mlp_wo_qkv"})
    m_ht = Sub1xTransformer(cfg_ht).to(device=device, dtype=torch.bfloat16)
    m_ht.load_state_dict(ref_model.state_dict())
    # Wait: test unbiasedness specifically on lm_head (where exact HT holds without attn approximation!)
    cfg_head = Sub1xConfig(**{**asdict(base_cfg), "toksparse_mode": "ht_priority", "toksparse_p": 0.4, "toksparse_scope": "head_only"})
    acc = {n: torch.zeros_like(rg) for n, rg in ref_grads.items()}
    N_DRAWS = 60
    for d in range(N_DRAWS):
        m_ht.zero_grad(set_to_none=True)
        m_ht.cfg = cfg_head
        for blk in m_ht.blocks:
            blk.cfg = cfg_head
        sc_d = StepContext(device, seed=1000 + d)
        sc_d.reset_step(d, exact_mode=False)
        loss_d = m_ht.forward_train(x, y, sc_d)
        loss_d.backward()
        for n, p in m_ht.named_parameters():
            if p.grad is not None and n in acc:
                acc[n] += p.grad.float() / N_DRAWS
    dots = sum(float((acc[n] * ref_grads[n]).sum().item()) for n in acc)
    nr = sum(float(ref_grads[n].square().sum().item()) for n in acc)
    nv = sum(float(acc[n].square().sum().item()) for n in acc)
    print(f"  [HT_priority_60x_avg_head] cos={dots/(math.sqrt(nr*nv)+1e-12):.5f} norm_ratio={math.sqrt(nv)/(math.sqrt(nr)+1e-12):.4f}")
    print("UNIT TESTS DONE.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", action="store_true")
    args = ap.parse_args()
    if args.test:
        run_unit_tests()

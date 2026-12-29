"""Consolidate all EXP-0128 experiment results into results.json and print Markdown tables."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

OUT_DIR = Path(__file__).resolve().parent


def load_json(name: str) -> list[dict[str, Any]]:
    p = OUT_DIR / name
    return json.loads(p.read_text()) if p.exists() else []


def compact_run(r: dict[str, Any]) -> dict[str, Any]:
    keep = [
        "name", "n_params", "batch_size", "grad_accum", "lr", "beta2",
        "budget_kind", "budget_val", "exact_warmup_frac", "exact_cooldown_frac",
        "use_compiled_baseline", "steps", "tokens_seen",
        "cum_flops", "cum_fwd_flops", "cum_bwd_flops", "cum_overhead_flops",
        "cum_wallclock_sec", "host_elapsed_sec", "ss_wc_sec",
        "bwd_flops_over_fwd_flops_step", "bwd_flops_over_fwd_flops_avg",
        "fwd_ms", "bwd_ms", "opt_ms", "total_ms",
        "bwd_ms_over_fwd_ms_avg", "bwd_ms_over_fwd_ms_sub",
        "peak_vram_mb", "final_val_bpb", "final_val_nll", "nan_hit",
        "mlp_avg_nnz_pct", "mlp_sparse_hit_rate",
        "vs_bf16", "vs_mxfp8", "curve",
    ]
    out = {k: r[k] for k in keep if k in r}
    if "ss_wc_sec" not in out and r.get("total_ms") and r.get("steps"):
        out["ss_wc_sec"] = r["total_ms"] * r["steps"] / 1000.0
    if "cfg" in r:
        c = r["cfg"]
        out["cfg_summary"] = {
            k: c[k] for k in [
                "d_model", "n_layers", "n_heads", "ff_dim", "act", "seq_len",
                "precision", "lm_bwd_mxfp8", "backdrop_mode", "backdrop_p",
                "toksparse_mode", "toksparse_p", "toksparse_scope",
                "neuronsparse_mode", "neuronsparse_p", "neuronsparse_score",
                "headsparse_mode", "headsparse_p",
                "sync_split_mode", "sync_split_dw_scale",
                "attn_lazy_dw_k", "lm_lazy_dw_k", "attn_dw_slice_p", "lm_dw_slice_p", "dw_slice_mode", "dw_slice_bf16",
                "relu2_elem_sparse", "relu2_elem_kernel", "relu2_elem_alpha_tok", "relu2_elem_l0_alpha", "relu2_elem_block_w", "relu2_elem_cutoff", "relu2_elem_ns_fallback_p",
                "subspace_mode", "subspace_rank",
                "stagger_dw_mode", "stagger_dw_p",
                "local_aux_every", "loop_passes", "phantom_k_bwd",
            ] if k in c
        }
    return out


def main():
    rounds = {
        "round0": load_json("results_round0.json"),
        "round1": load_json("results_round1.json"),
        "round1b": load_json("results_round1b.json"),
        "round2": load_json("results_round2.json"),
        "round3": load_json("results_round3.json"),
        "round35": load_json("results_round35.json"),
        "round38": load_json("results_round38.json"),
        "round4_full50m": load_json("results_round4_full50m.json"),
        "round4_wide": load_json("results_round4_wide.json"),
        "round5": load_json("results_round5.json"),
        "round6": load_json("results_round6.json"),
        "round7": load_json("results_round7.json"),
        "round8_full50m": load_json("results_round8_full50m.json"),
        "round8_wide": load_json("results_round8_wide.json"),
        "round9": load_json("results_round9.json"),
        "round10": load_json("results_round10.json"),
        "round10_wide": load_json("results_round10_wide.json"),
        "round11": load_json("results_round11.json"),
        "round11_full50m": load_json("results_round11_full50m.json"),
        "round12": load_json("results_round12.json"),
        "round12b": load_json("results_round12b.json"),
        "round12c": load_json("results_round12c.json"),
        "round12_full50m": load_json("results_round12_full50m.json"),
        "round12_wide": load_json("results_round12_wide.json"),
    }
    consolidated = {
        "experiment_id": "EXP-0128",
        "reishi_id": "113f0325-a11d-45ae-983b-fe26ce97f8d2",
        "hardware": "NVIDIA GeForce RTX 5070 (sm_120a, 48 SMs, 12 GB GDDR7)",
        "dataset": "tinystories_50m_v1 (52,428,800 train tok, 1,048,064 val tok, V=4096)",
        "rounds": {k: [compact_run(r) for r in v if isinstance(r, dict)] for k, v in rounds.items() if v},
    }
    out_path = OUT_DIR / "results.json"
    out_path.write_text(json.dumps(consolidated, indent=2))
    total = sum(len(v) for v in consolidated["rounds"].values())
    print(f"Wrote {out_path} ({total} runs across {len(consolidated['rounds'])} rounds)")


if __name__ == "__main__":
    main()

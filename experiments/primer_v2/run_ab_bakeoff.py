"""Controlled 5-Arm Blackwell A/B Bake-Off Orchestrator for Primer v2 on `SeedV0Model` Arm A2.

Protocol (100% iso-init, iso-unique-bytes, iso-token-budget):
  - Shared starting checkpoint: `seedv0-a2-rung0-ts` (`d=256`, `45.1M` backbone, TinyStories-warmed).
  - Step 1: Assemble 5 iso-size (`32M` unique verified UTF-8 bytes each) primer datasets:
      * `P0_v1_ctrl`         — exact 32M B shuffled sample of `OSAILABS/model1-primer-v1`
                               (88% main v1 + 12% mod_arith, matching v1's exact ratio)
      * `P1_grok_heavy`      — 50% 6-family Grokkable English Stories + 50% Core v2
      * `P2_thought_heavy`   — 50% IQ + Zebra/KK/Order + Sherlockian Mysteries + 50% Core v2
      * `P3_fmath_rich`      — 44% `openai-math` Frontier Math Stories + 56% Core v2
      * `P4_v2_balanced`     — 30% Grok + 25% Thought Modes + 15% Frontier Math + 30% Core v2
  - Step 2 (per arm):
      * Rung-0 Primer Phase (`d=256`): 50M BPE tok (`--dataset primer --curriculum-tiers`)
      * Post-Rung-0 240-Prompt Grok-v2 OOD Eval (`R=3`)
      * Exact Zero-Shock Growth (`d=256 -> 512`: `--grow-width 1 --graft-experts --grow-heads 1 --grow-hub 1`)
      * Rung-1 STEM Phase (`d=512`): 50M BPE tok `OSAILABS` STEM (`--primer-ratio-start 0.15 --primer-ratio-end 0.02 --eval-primer --eval-reasoning`)
      * Post-Rung-1 240-Prompt Grok-v2 OOD Eval (`R=3`)
  - Step 3: Aggregate all logs & eval JSONs into a clean scoreboard JSON (`ab_scoreboard.json`).
"""

from __future__ import annotations

import argparse
import json
import os
import random
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from experiments.byte_patch_ncm.primer_gen.generate_primer import PRIMER_SCHEMA
from experiments.primer_v2.generate_primer_v2 import mix_pools_to_dataset


def build_v1_control_slice(
    out_dir: Path,
    *,
    target_bytes: int = 32_000_000,
    seed: int = 202620,
    cache_dir: Path = Path("/content/osai_cpt/hf_cache"),
) -> dict[str, Any]:
    """Download & sample an exact iso-size (`target_bytes`) slice of `OSAILABS/model1-primer-v1`."""
    from huggingface_hub import HfApi, hf_hub_download

    repo_id = "OSAILABS/model1-primer-v1"
    files = sorted(f for f in HfApi().list_repo_files(repo_id, repo_type="dataset") if f.endswith(".parquet"))
    main_tr = [f for f in files if "/train/" in f]
    mod_tr = [f for f in files if "/mod_arith/" in f]
    val_f = [f for f in files if "/val/" in f]

    rng = random.Random(seed)

    def _sample_files(f_list: list[str], budget: int) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        shuf = list(f_list)
        rng.shuffle(shuf)
        for fn in shuf:
            lp = hf_hub_download(repo_id, filename=fn, repo_type="dataset", cache_dir=str(cache_dir))
            tbl = pq.read_table(lp)
            py = {c: tbl[c].to_pylist() for c in tbl.column_names}
            n = len(py["text"])
            for i in range(n):
                rows.append({f.name: py[f.name][i] for f in PRIMER_SCHEMA})
            if sum(int(r["n_bytes"]) for r in rows) >= budget * 2:
                break
        rng.shuffle(rows)
        picked: list[dict[str, Any]] = []
        acc = 0
        for r in rows:
            picked.append(r)
            acc += int(r["n_bytes"])
            if acc >= budget:
                break
        return picked

    mod_budget = round(target_bytes * 0.12) if mod_tr else 0
    main_budget = target_bytes - mod_budget
    tr_rows = _sample_files(main_tr, main_budget) + (_sample_files(mod_tr, mod_budget) if mod_tr else [])
    rng.shuffle(tr_rows)
    va_rows = _sample_files(val_f, 1_500_000) if val_f else tr_rows[-400:]

    tr_dir = out_dir / "data" / "train"
    va_dir = out_dir / "data" / "val"
    tr_dir.mkdir(parents=True, exist_ok=True)
    va_dir.mkdir(parents=True, exist_ok=True)
    for old in list(tr_dir.glob("*.parquet")) + list(va_dir.glob("*.parquet")):
        old.unlink()

    def _dump(rows: list[dict[str, Any]], dst: Path) -> None:
        buf = {f.name: [r[f.name] for r in rows] for f in PRIMER_SCHEMA}
        pq.write_table(pa.table(buf, schema=PRIMER_SCHEMA), dst / "shard_00000.parquet", compression="zstd")

    _dump(tr_rows, tr_dir)
    _dump(va_rows, va_dir)
    summ = {
        "mode": "v1_iso_control",
        "kept_docs": len(tr_rows),
        "kept_bytes": sum(int(r["n_bytes"]) for r in tr_rows),
        "val_docs": len(va_rows),
        "val_bytes": sum(int(r["n_bytes"]) for r in va_rows),
    }
    (out_dir / "primer_summary.json").write_text(json.dumps(summ, indent=2) + "\n", encoding="utf-8")
    return summ


def _run(cmd: list[str], *, env: dict[str, str], log_path: Path) -> None:
    print(f"\n>>> RUN: {' '.join(cmd)}", flush=True)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as lf:
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            env=env,
            bufsize=1,
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            lf.write(line)
            if any(
                tag in line
                for tag in (
                    "[EVAL ",
                    "[FINAL REASONING",
                    "[GROK-V2 ",
                    "ZERO-SHOCK",
                    "DONE CPT",
                    "Loaded [",
                    "step=",
                    "Error",
                    "Traceback",
                )
            ):
                print(line, end="", flush=True)
        rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"Command failed (rc={rc}); see {log_path}")


def _parse_cpt_jsonl(jsonl_path: Path) -> dict[str, Any]:
    out: dict[str, Any] = {}
    if not jsonl_path.exists():
        return out
    for line in jsonl_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        if "val_r3" in rec:
            out["last_eval"] = rec
        if "final_reasoning" in rec:
            out["final_reasoning"] = rec["final_reasoning"]
    return out


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run Controlled 5-Arm Primer v2 Blackwell Bake-Off on SeedV0Model Arm A2")
    p.add_argument("--base-dir", type=Path, default=Path("/content/osai_primer_v2"))
    p.add_argument(
        "--init-ts-ckpt",
        type=Path,
        default=Path("/content/checkpoints/model1-seed-ckpt/checkpoints/seedv0_non_ncm_primer/seedv0-a2-rung0-ts"),
    )
    p.add_argument(
        "--tokenizer-dir",
        type=Path,
        default=Path("/content/checkpoints/model1-seed-ckpt/tokenizer"),
    )
    p.add_argument("--mix-bytes", type=int, default=32_000_000)
    p.add_argument("--r0-tokens", type=int, default=50_000_000)
    p.add_argument("--r1-tokens", type=int, default=50_000_000)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument(
        "--arms",
        nargs="+",
        default=["P0_v1_ctrl", "P1_grok_heavy", "P2_thought_heavy", "P3_fmath_rich", "P4_v2_balanced"],
    )
    p.add_argument("--skip-mix", action="store_true")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    pools_root = args.base_dir / "pools"
    mixes_root = args.base_dir / "mixes"
    runs_root = args.base_dir / "runs"
    evals_root = args.base_dir / "evals"
    for d in (mixes_root, runs_root, evals_root):
        d.mkdir(parents=True, exist_ok=True)

    # 1. Assemble exact iso-32M B mixes
    if not args.skip_mix:
        print("=== Step 1: Assembling 5 Iso-Size Primer Mixes ===", flush=True)
        if "P0_v1_ctrl" in args.arms:
            s0 = build_v1_control_slice(mixes_root / "P0_v1_ctrl", target_bytes=args.mix_bytes)
            print("  Built P0_v1_ctrl:", s0, flush=True)

        mix_specs: dict[str, list[str]] = {
            "P1_grok_heavy": [
                f"{pools_root / 'pool_grok'}:0.50",
                f"{pools_root / 'pool_core_v2'}:0.50",
            ],
            "P2_thought_heavy": [
                f"{pools_root / 'pool_thought'}:0.50",
                f"{pools_root / 'pool_core_v2'}:0.50",
            ],
            "P3_fmath_rich": [
                f"{pools_root / 'pool_fmath'}:0.44",
                f"{pools_root / 'pool_core_v2'}:0.56",
            ],
            "P4_v2_balanced": [
                f"{pools_root / 'pool_grok'}:0.30",
                f"{pools_root / 'pool_thought'}:0.25",
                f"{pools_root / 'pool_fmath'}:0.15",
                f"{pools_root / 'pool_core_v2'}:0.30",
            ],
        }
        for arm_name, specs in mix_specs.items():
            if arm_name in args.arms:
                sm = mix_pools_to_dataset(specs, mixes_root / arm_name, target_bytes=args.mix_bytes)
                print(f"  Built {arm_name}: docs={sm['kept_docs']:,} bytes={sm['kept_bytes']/1e6:.2f}M", flush=True)

    repo_root = Path(__file__).resolve().parents[2]
    env = dict(os.environ)
    src_paths = [str(repo_root)]
    for grp in ("packages", "stages"):
        gdir = repo_root / grp
        if gdir.exists():
            for pdir in sorted(gdir.iterdir()):
                sdir = pdir / "src"
                if sdir.exists():
                    src_paths.append(str(sdir))
    env["PYTHONPATH"] = os.pathsep.join(src_paths)
    # Persist TorchInductor FX graph cache across identical-shape R0/R1 arms (~60 min saved!)
    ind_cache = args.base_dir / "inductor_cache"
    ind_cache.mkdir(parents=True, exist_ok=True)
    env["TORCHINDUCTOR_FX_GRAPH_CACHE"] = "1"
    env["TORCHINDUCTOR_CACHE_DIR"] = str(ind_cache)

    scoreboard_path = args.base_dir / "ab_scoreboard.json"
    scoreboard: dict[str, Any] = (
        json.loads(scoreboard_path.read_text(encoding="utf-8")) if scoreboard_path.exists() else {}
    )

    # 2. Run identical Rung-0 Primer -> Zero-Shock Grow -> Rung-1 STEM + Evals per arm
    for arm in args.arms:
        if arm in scoreboard and (evals_root / f"grok_v2_{arm}_r1.json").exists():
            print(f"\n=== SKIPPING ALREADY-COMPLETED ARM: {arm} ===", flush=True)
            continue
        t_arm = time.perf_counter()
        print(f"\n{'='*72}\n=== RUNNING CONTROLLED ARM: {arm} ===\n{'='*72}", flush=True)
        mix_dir = mixes_root / arm
        r0_tag = f"ab-{arm}-r0"
        r1_tag = f"ab-{arm}-r1"
        r0_dir = runs_root / r0_tag
        r1_dir = runs_root / r1_tag
        r0_ckpt = r0_dir / "ckpt_latest"
        r1_ckpt = r1_dir / "ckpt_latest"

        # Reuse existing OSAILABS hf_cache if present so STEM shards never re-download
        hf_cache_dst = args.base_dir / "hf_cache"
        hf_cache_src = Path("/content/osai_cpt/hf_cache")
        if not hf_cache_dst.exists() and hf_cache_src.exists():
            hf_cache_dst.symlink_to(hf_cache_src)

        # 2a. Rung-0 Primer (d=256, 50M BPE tok from identical seedv0-a2-rung0-ts)
        _run(
            [
                sys.executable,
                "-m",
                "experiments.seed_v0_cpt.train_cpt",
                "--init-ckpt-dir",
                str(args.init_ts_ckpt),
                "--work-dir",
                str(args.base_dir),
                "--run-tag",
                r0_tag,
                "--dataset",
                "primer",
                "--primer-dir",
                str(mix_dir),
                "--curriculum-tiers",
                "--target-tokens",
                str(args.r0_tokens),
                "--batch-size",
                str(args.batch_size),
                "--lr-muon",
                "1.2e-3",
                "--lr-adamw",
                "6e-4",
                "--warmup-steps",
                "60",
                "--lr-schedule",
                "wsd",
                "--ortho-mode",
                "polar_express",
                "--normuon",
                "--cautious-wd",
                "--pack-docs",
                "--mask-eod-cross-doc",
                "--compile",
                "--eval-every",
                "400",
                "--max-val-regression",
                "0",
                "--no-hf-push",
                "--eval-reasoning",
                "--seed",
                "42",
            ],
            env=env,
            log_path=r0_dir / "stdout.log",
        )

        # 2b. Post-Rung-0 240-Prompt Grok-v2 OOD Eval (R=3)
        grok_r0_json = evals_root / f"grok_v2_{arm}_r0.json"
        _run(
            [
                sys.executable,
                "-m",
                "experiments.primer_v2.eval_grok_v2",
                "--ckpt-dir",
                str(r0_ckpt),
                "--tokenizer-dir",
                str(args.tokenizer_dir),
                "--loops",
                "3",
                "--out-json",
                str(grok_r0_json),
            ],
            env=env,
            log_path=evals_root / f"grok_v2_{arm}_r0.log",
        )

        # 2c. Exact Zero-Shock Grow (d=256 -> 512) + Rung-1 OSAILABS STEM (50M BPE tok, 15%->2% taper)
        _run(
            [
                sys.executable,
                "-m",
                "experiments.seed_v0_cpt.train_cpt",
                "--init-ckpt-dir",
                str(r0_ckpt),
                "--work-dir",
                str(args.base_dir),
                "--run-tag",
                r1_tag,
                "--dataset",
                "osailabs",
                "--primer-dir",
                str(mix_dir),
                "--primer-ratio-start",
                "0.15",
                "--primer-ratio-end",
                "0.02",
                "--eval-primer",
                "--grow-width",
                "1",
                "--graft-experts",
                "--grow-heads",
                "1",
                "--grow-hub",
                "1",
                "--target-tokens",
                str(args.r1_tokens),
                "--batch-size",
                str(args.batch_size),
                "--lr-muon",
                "1.0e-3",
                "--lr-adamw",
                "5e-4",
                "--warmup-steps",
                "60",
                "--lr-schedule",
                "wsd",
                "--ortho-mode",
                "polar_express",
                "--normuon",
                "--cautious-wd",
                "--pack-docs",
                "--mask-eod-cross-doc",
                "--compile",
                "--eval-every",
                "400",
                "--no-hf-push",
                "--eval-reasoning",
                "--seed",
                "42",
            ],
            env=env,
            log_path=r1_dir / "stdout.log",
        )

        # 2d. Post-Rung-1 240-Prompt Grok-v2 OOD Eval (R=3)
        grok_r1_json = evals_root / f"grok_v2_{arm}_r1.json"
        _run(
            [
                sys.executable,
                "-m",
                "experiments.primer_v2.eval_grok_v2",
                "--ckpt-dir",
                str(r1_ckpt),
                "--tokenizer-dir",
                str(args.tokenizer_dir),
                "--loops",
                "3",
                "--out-json",
                str(grok_r1_json),
            ],
            env=env,
            log_path=evals_root / f"grok_v2_{arm}_r1.log",
        )

        r0_metrics = _parse_cpt_jsonl(r0_dir / "train_metrics.jsonl")
        r1_metrics = _parse_cpt_jsonl(r1_dir / "train_metrics.jsonl")
        g0 = json.loads(grok_r0_json.read_text(encoding="utf-8"))
        g1 = json.loads(grok_r1_json.read_text(encoding="utf-8"))

        scoreboard[arm] = {
            "elapsed_min": round((time.perf_counter() - t_arm) / 60.0, 2),
            "r0_metrics": r0_metrics,
            "r1_metrics": r1_metrics,
            "grok_v2_r0": g0["results"],
            "grok_v2_r1": g1["results"],
        }
        scoreboard_path.write_text(json.dumps(scoreboard, indent=2) + "\n", encoding="utf-8")
        print(f">>> SAVED SCOREBOARD FOR {arm} ({scoreboard[arm]['elapsed_min']:.1f}m)", flush=True)

    print("\n=== ALL BAKE-OFF ARMS COMPLETE ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

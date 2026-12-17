"""Unified CLI (`model1-data`) for corpus classification, sluice curation, mixing & provenance.

Examples:
    uv run model1-data sluice --config recipes/data/sluice_default.yaml --inputs raw.jsonl --out out/curated --ledger ledger.yaml
    uv run model1-data mix --config recipes/data/mixer_stage1_pretrain.yaml --out out/packed --ledger ledger.yaml
    uv run model1-data verify-provenance --ledger ledger.yaml --check-files
    uv run model1-data trace-lineage --ledger ledger.yaml --record-id mix_pack:...
    uv run model1-data export-card --ledger ledger.yaml --record-id mix_pack:... --out DATASET_CARD.md
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from model1.data.classifier import (
    ClassifierConfig,
    CorpusScorer,
    DistilledCorpusClassifier,
    HeuristicBootstrapScorer,
    train_distilled_classifier_jax,
)
from model1.data.distill import read_teacher_signals_parquet
from model1.data.mixer import StageMixConfig, run_mixer
from model1.data.provenance import ArtifactRef, ProvenanceLedger, sha256_file
from model1.data.sluice import SluiceConfig, run_sluice


def _load_or_new_ledger(path: Path | None) -> ProvenanceLedger | None:
    if path is None:
        return None
    if path.exists():
        return ProvenanceLedger.load(path)
    return ProvenanceLedger()


def _cmd_train_classifier(args: argparse.Namespace) -> int:
    cfg = ClassifierConfig.from_yaml(args.config) if args.config else ClassifierConfig()
    rows = read_teacher_signals_parquet(args.signals)
    in_ref = ArtifactRef(
        name=args.signals.name,
        uri=str(args.signals),
        sha256=sha256_file(args.signals),
        format="parquet",
        num_records=len(rows),
        num_tokens=sum(r.num_tokens for r in rows),
        size_bytes=args.signals.stat().st_size,
    )
    ledger = _load_or_new_ledger(args.ledger)
    _, metrics, rec, new_ledger = train_distilled_classifier_jax(
        rows,
        cfg,
        output_path=args.out,
        input_artifacts=(in_ref,),
        parent_ids=tuple(args.parent_id or ()),
        ledger=ledger,
    )
    if new_ledger is not None and args.ledger is not None:
        new_ledger.save(args.ledger)
    print(
        f"Trained classifier -> {args.out} | loss {metrics['initial_loss']:.4f} -> "
        f"{metrics['final_loss']:.4f} | record_id={rec.record_id if rec else 'none'}"
    )
    return 0


def _cmd_sluice(args: argparse.Namespace) -> int:
    cfg = SluiceConfig.from_yaml(args.config) if args.config else SluiceConfig()
    scorer: CorpusScorer
    if args.classifier is not None:
        scorer = DistilledCorpusClassifier.load(args.classifier)
    else:
        scorer = HeuristicBootstrapScorer()

    ledger = _load_or_new_ledger(args.ledger)
    report, outputs, rec, new_ledger = run_sluice(
        args.inputs,
        args.out,
        cfg,
        scorer,
        parent_ids=tuple(args.parent_id or ()),
        ledger=ledger,
    )
    if new_ledger is not None and args.ledger is not None:
        new_ledger.save(args.ledger)
    print(
        f"Sluice complete ({cfg.dataset_name}) | scored={report.chunks_scored} "
        f"kept_S={report.kept_tier_s} kept_A={report.kept_tier_a} "
        f"keep={report.keep_rate_pct:.1f}% | shards={len(outputs)} | record_id={rec.record_id}"
    )
    return 0


def _cmd_mix(args: argparse.Namespace) -> int:
    cfg = StageMixConfig.from_yaml(args.config)
    ledger = _load_or_new_ledger(args.ledger)
    report, _, rec, new_ledger = run_mixer(
        cfg,
        args.out,
        base_dir=args.base_dir,
        parent_ids=tuple(args.parent_id or ()),
        ledger=ledger,
    )
    if new_ledger is not None and args.ledger is not None:
        new_ledger.save(args.ledger)
    print(
        f"Mixed {cfg.stage_name} | docs={report.total_documents} tokens={report.total_tokens:,} "
        f"parquet={report.n_parquet_shards} bin={report.n_bin_shards} | record_id={rec.record_id}"
    )
    return 0


def _cmd_verify_provenance(args: argparse.Namespace) -> int:
    ledger = ProvenanceLedger.load(args.ledger)
    errors = ledger.verify(check_local_files=args.check_files, base_dir=args.base_dir)
    if errors:
        print("Provenance verification FAILED:", file=sys.stderr)
        for err in errors:
            print(f"  - {err}", file=sys.stderr)
        return 1
    print(f"Provenance ledger verified ({len(ledger.records)} records, 0 errors).")
    return 0


def _cmd_trace_lineage(args: argparse.Namespace) -> int:
    ledger = ProvenanceLedger.load(args.ledger)
    chain = ledger.trace_lineage(args.record_id)
    for step, rec in enumerate(chain, start=1):
        print(
            f"{step}. [{rec.stage.value}] {rec.record_id} ({rec.name}) "
            f"parents={list(rec.parent_ids)} outputs={len(rec.outputs)}"
        )
    return 0


def _cmd_export_card(args: argparse.Namespace) -> int:
    ledger = ProvenanceLedger.load(args.ledger)
    md = ledger.export_dataset_card_markdown(args.record_id)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(md, encoding="utf-8")
        print(f"Wrote dataset card provenance -> {args.out}")
    else:
        print(md)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="model1-data", description="OSAI Labs Model 1 data pipeline CLI.")
    sub = parser.add_subparsers(dest="command", required=True)

    p_train = sub.add_parser("train-classifier", help="Train JAX multi-head corpus classifier from teacher signals.")
    p_train.add_argument("--signals", type=Path, required=True, help="Parquet file of TeacherSignalRow labels.")
    p_train.add_argument("--out", type=Path, required=True, help="Output `.npz` classifier checkpoint path.")
    p_train.add_argument("--config", type=Path, default=None, help="Optional ClassifierConfig YAML.")
    p_train.add_argument("--ledger", type=Path, default=None, help="Provenance ledger YAML/JSON to update.")
    p_train.add_argument("--parent-id", action="append", help="Upstream provenance record_id(s).")
    p_train.set_defaults(func=_cmd_train_classifier)

    p_sluice = sub.add_parser("sluice", help="Dedup, classify, and filter raw corpora into curated Parquet shards.")
    p_sluice.add_argument("--inputs", type=Path, nargs="+", required=True, help="Raw JSONL/Parquet/txt files.")
    p_sluice.add_argument("--out", type=Path, required=True, help="Output directory for curated Parquet shards.")
    p_sluice.add_argument("--config", type=Path, default=None, help="Optional SluiceConfig YAML.")
    p_sluice.add_argument("--classifier", type=Path, default=None, help="Trained `.npz` classifier checkpoint.")
    p_sluice.add_argument("--ledger", type=Path, default=None, help="Provenance ledger YAML/JSON to update.")
    p_sluice.add_argument("--parent-id", action="append", help="Upstream provenance record_id(s).")
    p_sluice.set_defaults(func=_cmd_sluice)

    p_mix = sub.add_parser("mix", help="Mix curated Parquet domains into training Parquet and/or packed .bin shards.")
    p_mix.add_argument("--config", type=Path, required=True, help="StageMixConfig YAML.")
    p_mix.add_argument("--out", type=Path, required=True, help="Output directory for mixed shards.")
    p_mix.add_argument("--base-dir", type=Path, default=None, help="Optional base directory for relative Parquet paths.")
    p_mix.add_argument("--ledger", type=Path, default=None, help="Provenance ledger YAML/JSON to update.")
    p_mix.add_argument("--parent-id", action="append", help="Additional upstream provenance record_id(s).")
    p_mix.set_defaults(func=_cmd_mix)

    p_ver = sub.add_parser("verify-provenance", help="Verify cryptographic hashes & DAG integrity of a ledger.")
    p_ver.add_argument("--ledger", type=Path, required=True)
    p_ver.add_argument("--check-files", action="store_true", help="Also verify on-disk SHA-256 of output files.")
    p_ver.add_argument("--base-dir", type=Path, default=None)
    p_ver.set_defaults(func=_cmd_verify_provenance)

    p_trace = sub.add_parser("trace-lineage", help="Print upstream ancestry chain for a provenance record.")
    p_trace.add_argument("--ledger", type=Path, required=True)
    p_trace.add_argument("--record-id", type=str, required=True)
    p_trace.set_defaults(func=_cmd_trace_lineage)

    p_card = sub.add_parser("export-card", help="Render Hugging Face Dataset Card provenance markdown.")
    p_card.add_argument("--ledger", type=Path, required=True)
    p_card.add_argument("--record-id", type=str, required=True)
    p_card.add_argument("--out", type=Path, default=None)
    p_card.set_defaults(func=_cmd_export_card)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())

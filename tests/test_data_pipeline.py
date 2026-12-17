"""End-to-end tests for teacher distillation, corpus classification, sluice dedup, mixing & provenance."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import pytest

from model1.data import (
    ArtifactRef,
    ByteFallbackTokenizer,
    ClassifierConfig,
    ContentType,
    DedupConfig,
    DistillConfig,
    DistilledCorpusClassifier,
    DomainMixSpec,
    HeuristicBootstrapScorer,
    ModelRef,
    ProvenanceLedger,
    ProvenanceStage,
    QualityRegime,
    SluiceConfig,
    SluiceDeduplicator,
    StageMixConfig,
    TeacherSignalRow,
    TopKLogitShard,
    classify_quality_regime,
    compute_data_value,
    compute_nll_and_ic_drop,
    compute_teacher_ceiling,
    load_topk_logit_shard,
    make_provenance_record,
    read_teacher_signals_parquet,
    record_teacher_distillation,
    run_mixer,
    run_sluice,
    save_topk_logit_shard,
    sha256_file,
    train_distilled_classifier_jax,
    write_teacher_signals_parquet,
)
from model1.data.cli import main as data_cli_main


def test_distill_topk_shard_ceilings_and_signals(tmp_path: Path) -> None:
    cfg = DistillConfig(teacher_model_id="Qwen/Qwen4-32B-FP8", top_k=4)

    # Structured chunk: NLL drops sharply from early tokens (2.6) to late tokens (1.1) -> Goldilocks
    structured_nlls = np.concatenate([np.full(16, 2.6), np.full(16, 1.8), np.full(32, 1.1)]).astype(
        np.float16
    )
    mean_nll, ic_drop = compute_nll_and_ic_drop(structured_nlls)
    assert mean_nll == pytest.approx(1.65, abs=0.05)
    assert ic_drop > 1.2
    regime = classify_quality_regime(mean_nll, ic_drop, cfg)
    assert regime == QualityRegime.GOLDILOCKS.value

    # Boilerplate chunk (ultra-low NLL) vs Incompressible noise (ultra-high NLL)
    assert classify_quality_regime(0.35, 0.05, cfg) == QualityRegime.BOILERPLATE.value
    assert classify_quality_regime(4.50, -0.10, cfg) == QualityRegime.INCOMPRESSIBLE.value

    dv_gold = compute_data_value(
        edu_score=4.5, nll=mean_nll, ic_drop=ic_drop, p_trivia=0.02, regime=regime
    )
    dv_spam = compute_data_value(
        edu_score=0.6, nll=0.35, ic_drop=-0.2, p_trivia=0.92, regime="Boilerplate"
    )
    assert dv_gold > 1.8 and dv_spam < -1.5

    # Sparse top-K logit shard round-trip + teacher ceiling calculation
    token_ids = np.arange(64, dtype=np.int32)
    topk_ids = np.stack([token_ids, token_ids + 1, token_ids + 2, token_ids + 3], axis=-1)
    topk_ids[0, 0] = 999  # miss top-1 on token 0, still hit in top-4? make it miss top-1 only
    topk_ids[0, 1] = 0
    topk_logprobs = np.full((64, 4), -0.5, dtype=np.float16)

    shard = TopKLogitShard(
        token_ids=token_ids,
        topk_ids=topk_ids,
        topk_logprobs=topk_logprobs,
        token_nlls=structured_nlls,
    )
    shard_path = tmp_path / "shard_000_top4.npz"
    art = save_topk_logit_shard(shard_path, shard)
    assert art.num_tokens == 64
    loaded = load_topk_logit_shard(shard_path)
    assert np.array_equal(loaded.token_ids, token_ids)
    assert np.array_equal(loaded.topk_ids, topk_ids)

    ceiling = compute_teacher_ceiling(loaded, split_name="val_code", total_utf8_bytes=256)
    assert ceiling.bytes_per_token == pytest.approx(4.0)
    assert ceiling.teacher_topk_pct == pytest.approx(100.0)
    assert ceiling.teacher_top1_pct == pytest.approx(100.0 * 63 / 64, abs=0.1)


def test_exact_and_minhash_lsh_deduplication() -> None:
    deduper = SluiceDeduplicator(
        DedupConfig(enable_exact=True, enable_near_dedup=True, shingle_words=4, num_perm=64, num_bands=16)
    )
    base = (
        "Theorem 1: For any compact Riemannian manifold with strictly positive Ricci curvature, "
        "the fundamental group is finite and the diameter obeys the Bonnet Myers bound."
    )
    exact_ws_variant = "   " + base.upper().replace("  ", " ") + "\n"
    near_dup = base.replace("Bonnet Myers bound.", "classic Bonnet Myers upper bound.")
    distinct = (
        "def quicksort(items: list[int]) -> list[int]: "
        "if len(items) <= 1: return items; pivot = items[0]; return quicksort([x for x in items[1:] if x <= pivot])"
    )

    assert deduper.check_and_add(base) == (False, "")
    assert deduper.check_and_add(exact_ws_variant) == (True, "exact")
    assert deduper.check_and_add(near_dup) == (True, "near")
    assert deduper.check_and_add(distinct) == (False, "")
    assert deduper.exact_dups == 1
    assert deduper.near_dups == 1
    assert deduper.unique_kept == 2


def test_full_sluice_mix_and_cryptographic_provenance_dag(tmp_path: Path) -> None:
    # 1. Create two raw corpora (code + math) with gold docs, tier-A docs, duplicates, boilerplate & eval holdouts
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    code_jsonl = raw_dir / "raw_code.jsonl"
    math_jsonl = raw_dir / "raw_math.jsonl"

    code_records = [
        {
            "doc_id": f"code_{i}",
            "text": (
                f"def solve_graph_dp_{i}(edges, n):\n"
                "    # Step 1: topological sort and dynamic programming over DAG paths.\n"
                "    # Therefore each transition updates shortest distance cleanly in O(V + E).\n"
                "    dist = [10**9] * n\n"
                "    dist[0] = 0\n"
                "    for u, v, w in edges:\n"
                "        if dist[u] + w < dist[v]:\n"
                "            dist[v] = dist[u] + w\n"
                "    return dist\n"
            ),
        }
        for i in range(12)
    ]
    # Add an exact duplicate and HTML boilerplate spam
    code_records.append({"doc_id": "code_dup", "text": code_records[0]["text"]})
    code_records.append(
        {
            "doc_id": "code_spam",
            "text": "<!DOCTYPE html><html><head><title>Spam</title></head><body>Buy now buy now buy now</body></html>"
            * 3,
        }
    )
    code_jsonl.write_text("\n".join(json.dumps(r) for r in code_records) + "\n", encoding="utf-8")

    # Multi-chunk math document so we can verify Stage 2 stitch_long=True!
    math_records = [
        {
            "doc_id": f"math_{i}",
            "text": (
                f"Theorem {i}: Let f be a smooth convex function on R^n with L-Lipschitz gradient. "
                "Step 1: Apply the descent lemma along the negative gradient step. "
                "Step 2: Sum the telescoping inequalities across k = 0..T-1 iterations. "
                "Therefore the optimality gap converges at rate O(L / T) with explicit constant bounds. "
            )
            * 3,
        }
        for i in range(10)
    ]
    math_jsonl.write_text("\n".join(json.dumps(r) for r in math_records) + "\n", encoding="utf-8")

    # 2. Initialize provenance ledger with Raw Source + Teacher Distillation nodes
    ledger = ProvenanceLedger(ledger_name="test-model1-ledger")
    raw_code_ref = ArtifactRef(
        name=code_jsonl.name,
        uri=str(code_jsonl),
        sha256=sha256_file(code_jsonl),
        format="jsonl",
        num_records=len(code_records),
        license="apache-2.0",
    )
    raw_math_ref = ArtifactRef(
        name=math_jsonl.name,
        uri=str(math_jsonl),
        sha256=sha256_file(math_jsonl),
        format="jsonl",
        num_records=len(math_records),
        license="cc-by-4.0",
    )
    raw_rec = make_provenance_record(
        stage=ProvenanceStage.RAW_SOURCE,
        name="raw-seed-corpora",
        outputs=(raw_code_ref, raw_math_ref),
    )
    ledger = ledger.append(raw_rec)

    # Emit a teacher distillation signal file + provenance node
    scorer = HeuristicBootstrapScorer()
    sample_texts = [r["text"] for r in code_records[:6]] + [r["text"] for r in math_records[:6]]
    sample_scores = scorer.score_texts(sample_texts)
    sig_rows = [
        TeacherSignalRow(
            doc_id=f"sig_{i}",
            chunk_idx=0,
            text=txt,
            num_tokens=max(1, len(txt) // 4),
            nll=sc.nll,
            ic_drop=sc.ic_drop,
            edu_score=sc.edu_score,
            data_value=sc.data_value,
            regime=sc.regime.value,
            content_type=sc.content_type.value,
            p_trivia=sc.p_trivia,
            source_dataset="seed",
        )
        for i, (txt, sc) in enumerate(zip(sample_texts, sample_scores, strict=True))
    ]
    sig_path = tmp_path / "distill" / "teacher_signals.parquet"
    sig_art = write_teacher_signals_parquet(sig_path, sig_rows)
    assert len(read_teacher_signals_parquet(sig_path)) == len(sig_rows)

    distill_rec, ledger = record_teacher_distillation(
        name="qwen4-signal-distill",
        cfg=DistillConfig(teacher_model_id="Qwen/Qwen4-32B-FP8", top_k=16),
        inputs=(raw_code_ref, raw_math_ref),
        outputs=(sig_art,),
        parent_ids=(raw_rec.record_id,),
        ledger=ledger,
    )
    assert ledger is not None

    # 3. Run Sluice Box on both raw corpora (with eval holdout enabled on code!)
    sluice_code_cfg = SluiceConfig(
        dataset_name="code_v1",
        domain="code",
        license="apache-2.0",
        min_chars=40,
        chunk_chars=600,
        eval_holdout_mod=5,  # deterministically reserves ~20% for eval holdout
        dedup=DedupConfig(enable_exact=True, enable_near_dedup=False),
    )
    code_rep, code_outs, code_rec, ledger = run_sluice(
        [code_jsonl],
        tmp_path / "curated" / "code",
        sluice_code_cfg,
        scorer,
        parent_ids=(raw_rec.record_id, distill_rec.record_id),
        ledger=ledger,
    )
    assert ledger is not None
    assert code_rep.deduped_exact >= 1
    assert code_rep.dropped_quality >= 1  # HTML spam dropped
    assert code_rep.kept_tier_s > 0
    assert code_rep.held_out_eval_docs >= 1

    # Verify strict zero-leakage between eval holdout and curated train Parquet
    train_code_parquets = [Path(a.uri) for a in code_outs if a.split == "train"]
    eval_code_parquets = [Path(a.uri) for a in code_outs if a.split == "eval"]
    assert train_code_parquets and eval_code_parquets
    train_ids = set(pq.read_table(train_code_parquets[0])["doc_id"].to_pylist())
    eval_ids = set(pq.read_table(eval_code_parquets[0])["doc_id"].to_pylist())
    assert train_ids.isdisjoint(eval_ids)

    sluice_math_cfg = SluiceConfig(
        dataset_name="math_v1",
        domain="math",
        license="cc-by-4.0",
        min_chars=40,
        chunk_chars=350,  # forces multiple chunks per math doc to test stitch_long!
        eval_holdout_mod=0,
        dedup=DedupConfig(enable_exact=True, enable_near_dedup=False),
    )
    math_rep, math_outs, math_rec, ledger = run_sluice(
        [math_jsonl],
        tmp_path / "curated" / "math",
        sluice_math_cfg,
        scorer,
        parent_ids=(raw_rec.record_id, distill_rec.record_id),
        ledger=ledger,
    )
    assert ledger is not None
    assert math_rep.kept_tier_s >= 10
    train_math_parquets = [Path(a.uri) for a in math_outs if a.split == "train"]

    # 4. Run Curriculum Mixer — Stage 1 (broad pretrain) & Stage 2 (tier_s_only + stitch_long)
    tok = ByteFallbackTokenizer(tokenizer_id="model1-utf8-byte-v0", eod_id=256)
    stage1_cfg = StageMixConfig(
        stage_name="stage1",
        tokenizer_id=tok.tokenizer_id,
        vocab_size=tok.vocab_size,
        eod_id=tok.eod_id,
        token_dtype="uint16",
        tier_s_only=False,
        stitch_long=False,
        target_total_tokens=4000,
        tokens_per_bin_shard=2000,
        emit_parquet=True,
        emit_packed_bin=True,
        domains=(
            DomainMixSpec(
                name="code",
                parquet_paths=tuple(str(p) for p in train_code_parquets),
                weight=0.5,
                provenance_parent_id=code_rec.record_id,
            ),
            DomainMixSpec(
                name="math",
                parquet_paths=tuple(str(p) for p in train_math_parquets),
                weight=0.5,
                provenance_parent_id=math_rec.record_id,
            ),
        ),
    )
    s1_rep, s1_manifest, s1_rec, ledger = run_mixer(
        stage1_cfg, tmp_path / "mixed" / "stage1", tokenizer=tok, ledger=ledger
    )
    assert ledger is not None
    assert s1_rep.total_tokens >= 4000
    assert s1_rep.n_bin_shards >= 2
    assert s1_rep.n_parquet_shards >= 1
    assert s1_manifest.total_tokens() == s1_rep.total_tokens
    # Both domains closely hit 50/50 mix
    assert 35.0 <= s1_rep.domain_actual_pct["code"] <= 65.0
    assert 35.0 <= s1_rep.domain_actual_pct["math"] <= 65.0

    # Verify packed binary shard decodes cleanly with exact EOD boundaries
    bin0 = np.fromfile(tmp_path / "mixed" / "stage1" / s1_rep.bin_shards[0], dtype=np.uint16)
    assert int(np.sum(bin0 == tok.eod_id)) >= 1

    # Stage 2: tier_s_only=True + stitch_long=True -> longer stitched math documents!
    stage2_cfg = replace(
        stage1_cfg,
        stage_name="stage2",
        tier_s_only=True,
        stitch_long=True,
        target_total_tokens=3000,
    )
    s2_rep, _, s2_rec, ledger = run_mixer(
        stage2_cfg, tmp_path / "mixed" / "stage2", tokenizer=tok, ledger=ledger
    )
    assert ledger is not None
    assert s2_rep.doc_len_tokens["max"] > s1_rep.doc_len_tokens["max"]

    # 5. Persist & verify complete cryptographic provenance trail + tamper detection + Dataset Card
    ledger_path = tmp_path / "provenance_ledger.yaml"
    ledger.save(ledger_path)
    reloaded = ProvenanceLedger.load(ledger_path)
    assert reloaded.verify(check_local_files=True) == []

    chain = reloaded.trace_lineage(s2_rec.record_id)
    stages_in_chain = [r.stage for r in chain]
    assert ProvenanceStage.RAW_SOURCE in stages_in_chain
    assert ProvenanceStage.TEACHER_DISTILL in stages_in_chain
    assert ProvenanceStage.SLUICE_CURATE in stages_in_chain
    assert chain[-1].record_id == s2_rec.record_id

    card_md = reloaded.export_dataset_card_markdown(s2_rec.record_id)
    assert "https://huggingface.co/OSAILABS" in card_md
    assert "Qwen/Qwen4-32B-FP8" in card_md
    assert "apache-2.0" in card_md and "cc-by-4.0" in card_md

    # Verify CLI verify-provenance & trace-lineage succeed
    assert data_cli_main(["verify-provenance", "--ledger", str(ledger_path), "--check-files"]) == 0
    assert data_cli_main(["trace-lineage", "--ledger", str(ledger_path), "--record-id", s1_rec.record_id]) == 0

    # Tamper detection: corrupting a packed shard on disk MUST fail verification!
    target_bin = tmp_path / "mixed" / "stage1" / s1_rep.bin_shards[0]
    target_bin.write_bytes(target_bin.read_bytes() + b"\x00")
    tamper_errors = reloaded.verify(check_local_files=True)
    assert any("SHA-256 mismatch" in e for e in tamper_errors)


def test_jax_distilled_classifier_training_and_scoring(tmp_path: Path) -> None:
    pytest.importorskip("jax")
    pytest.importorskip("optax")

    # Synthetic teacher-distilled training set contrasting high-value STEM/code vs HTML spam
    rows: list[TeacherSignalRow] = []
    for i in range(24):
        rows.append(
            TeacherSignalRow(
                doc_id=f"hq_{i}",
                chunk_idx=0,
                text=(
                    f"Theorem {i}: def compute_eigenvalues_{i}(matrix): "
                    "Step 1: Perform Householder tridiagonalization. "
                    "Therefore convergence of QR iteration is cubic."
                ),
                num_tokens=48,
                nll=1.35,
                ic_drop=1.30,
                edu_score=4.5,
                data_value=2.1,
                regime=QualityRegime.GOLDILOCKS.value,
                content_type=ContentType.CODE_SYSTEMS.value,
                p_trivia=0.02,
            )
        )
        rows.append(
            TeacherSignalRow(
                doc_id=f"spam_{i}",
                chunk_idx=0,
                text=(
                    f"<!DOCTYPE html><html><body>click here subscribe coupon deal {i} "
                    "buy now buy now footer copyright nav menu</body></html>"
                ),
                num_tokens=32,
                nll=0.40,
                ic_drop=-0.25,
                edu_score=0.5,
                data_value=-1.6,
                regime=QualityRegime.BOILERPLATE.value,
                content_type=ContentType.TRIVIA_BOILERPLATE.value,
                p_trivia=0.95,
            )
        )

    cfg = ClassifierConfig(
        model_name="test-sluice-clf",
        num_buckets=512,
        embed_dim=24,
        hidden_dim=32,
        max_features_per_chunk=64,
        learning_rate=1e-2,
        batch_size=16,
        epochs=25,
        seed=7,
    )
    ledger = ProvenanceLedger()
    ckpt_path = tmp_path / "classifier.npz"
    _model, metrics, rec, new_ledger = train_distilled_classifier_jax(
        rows,
        cfg,
        output_path=ckpt_path,
        ledger=ledger,
    )
    assert metrics["final_loss"] < metrics["initial_loss"] * 0.25
    assert rec is not None and new_ledger is not None
    assert new_ledger.verify(check_local_files=True) == []

    # Reload checkpoint in pure NumPy and verify strong separation between STEM/code and HTML spam
    loaded = DistilledCorpusClassifier.load(ckpt_path)
    assert loaded.model_ref == ModelRef(
        model_id=cfg.hf_repo_id or cfg.model_name,
        revision="local",
        weights_sha256=sha256_file(ckpt_path),
        role="classifier",
    )
    scores = loaded.score_texts(
        [
            "Theorem 99: def compute_eigenvalues_99(matrix): Step 1: Householder QR convergence.",
            "<!DOCTYPE html><html><body>click here subscribe coupon deal buy now footer menu</body></html>",
        ]
    )
    assert scores[0].data_value > scores[1].data_value + 2.0
    assert scores[0].edu_score > scores[1].edu_score + 2.5
    assert scores[0].content_type == ContentType.CODE_SYSTEMS
    assert scores[1].content_type == ContentType.TRIVIA_BOILERPLATE
    assert scores[0].regime == QualityRegime.GOLDILOCKS
    assert scores[1].regime == QualityRegime.BOILERPLATE

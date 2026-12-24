"""Offline tests for OSAI Labs Hugging Face curation recipes, Dataset Cards & provenance publishing."""

from __future__ import annotations

from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import yaml

from model1.data.hf_publish import (
    HFCurationRecipe,
    HFUpstreamSource,
    build_domain_manifest,
    build_hf_dataset_card,
    extract_row_text_and_meta,
    format_messages_plain,
)


def test_nemotron_wave1_recipe_roundtrip() -> None:
    recipe_path = Path("recipes/data/osailabs_nemotron_v1.yaml")
    recipe = HFCurationRecipe.from_yaml(recipe_path)
    assert recipe.hf_org == "OSAILABS"
    assert recipe.classifier_repo_id == "OSAILABS/model1-quality-classifier-v1"
    assert len(recipe.sources) == 8
    target_repos = {s.target_repo for s in recipe.sources}
    assert target_repos == {
        "OSAILABS/model1-pretrain-math",
        "OSAILABS/model1-pretrain-code",
        "OSAILABS/model1-pretrain-science",
        "OSAILABS/model1-pretrain-web",
    }
    for src in recipe.sources:
        assert src.eval_holdout_mod == 100
        assert src.file_patterns


def test_extract_row_text_across_nemotron_schemas() -> None:
    src = HFUpstreamSource(
        source_slug="test_src",
        repo_id="nvidia/Test",
        target_repo="OSAILABS/model1-pretrain-math",
        domain="math",
        file_patterns=("*.parquet",),
        default_license="cc-by-4.0",
    )

    # 1. Plain text schema (Nemotron-Pretraining-Specialized-v1)
    did1, txt1, lic1 = extract_row_text_and_meta(
        {"uuid": "u-1", "text": "Theorem 1: Every prime > 2 is odd.", "license": "cc-by-sa-4.0"},
        src,
        0,
    )
    assert did1 == "u-1"
    assert "Theorem 1" in txt1
    assert lic1 == "cc-by-sa-4.0"

    # 2. Messages schema (Nemotron-Math-v2 / Nemotron-Science-v1) — no special chat tokens!
    msgs = [
        {"role": "user", "content": "Prove sqrt(2) is irrational."},
        {"role": "assistant", "reasoning_content": "Assume p/q in lowest terms.", "content": "Contradiction."},
    ]
    did2, txt2, lic2 = extract_row_text_and_meta({"uuid": "u-2", "messages": msgs}, src, 1)
    assert did2 == "u-2"
    assert lic2 == "cc-by-4.0"
    assert "### Prompt" in txt2 and "### Response" in txt2 and "Contradiction." in txt2
    assert "<|im_start|>" not in txt2

    # 3. Stringified JSON messages
    assert "### Prompt" in format_messages_plain('[{"role": "user", "content": "Hello"}]')


def test_manifest_and_dataset_card_yaml_valid(tmp_path: Path) -> None:
    shard_dir = tmp_path / "data" / "nemotron_math_textbooks" / "tier_s"
    shard_dir.mkdir(parents=True)
    pq.write_table(
        pa.table({"doc_id": ["a", "b"], "text": ["x" * 200, "y" * 200], "tok_len": [64, 96]}),
        shard_dir / "shard_00000.parquet",
    )

    manifest = build_domain_manifest(
        dataset_name="OSAILABS/model1-pretrain-math",
        version="osailabs-nemotron-v1",
        repo_root=tmp_path,
    )
    assert len(manifest.shards) == 1
    assert manifest.shards[0].num_documents == 2
    assert manifest.total_tokens() == 160
    assert len(manifest.shards[0].sha256) == 64

    card = build_hf_dataset_card(
        repo_id="OSAILABS/model1-pretrain-math",
        domain="math",
        recipe_name="osailabs-nemotron-v1",
        classifier_provenance={
            "repo_id": "OSAILABS/model1-quality-classifier-v1",
            "revision": "b9c962ab908082aa404f492c7386c231d82dda49",
            "weights_sha256": "82d160d596324bd65986d2613676abd58922535f7f5774a4b0c495634719d6f4",
        },
        source_reports=[
            {
                "source_slug": "nemotron_math_textbooks",
                "upstream_repo_id": "nvidia/Nemotron-Pretraining-Specialized-v1",
                "upstream_revision": "8c4581f6d27b77bf4b71ed957dcb227263fd5931",
                "docs_scored": 1000,
                "kept_tier_s": 400,
                "kept_tier_a": 300,
                "deduped_exact": 25,
                "held_out_eval_docs": 10,
                "tier_s_tokens_m": 1.25,
                "tier_a_tokens_m": 0.75,
                "mean_edu_all": 3.10,
                "mean_edu_kept": 3.72,
                "license": "cc-by-4.0",
            }
        ],
        licenses=["cc-by-4.0"],
        ledger_record_ids=["sluice_curate:0123456789abcdef"],
    )
    assert card.startswith("---\n")
    yaml_block = card.split("---\n", 2)[1]
    meta = yaml.safe_load(yaml_block)
    assert meta["license"] == "cc-by-4.0"
    assert any(c["config_name"] == "tier_s" for c in meta["configs"])
    assert any(c["config_name"] == "nemotron_math_textbooks" for c in meta["configs"])
    assert "82d160d596324bd65986d2613676abd58922535f7f5774a4b0c495634719d6f4" in card


def test_upstream_source_shard_slice_and_slop_defaults() -> None:
    src = HFUpstreamSource(
        source_slug="dolmino_pes2o_p01",
        repo_id="allenai/dolmino-mix-1124",
        target_repo="OSAILABS/model1-pretrain-science",
        domain="science",
        file_patterns=("data/pes2o/*.json.gz",),
        shard_start=0,
        shard_end=13,
        tier_s_max_p_slop=0.30,
        tier_a_max_p_slop=0.50,
    )
    assert src.shard_start == 0
    assert src.shard_end == 13
    assert src.tier_s_max_p_slop == 0.30
    assert src.tier_a_max_p_slop == 0.50


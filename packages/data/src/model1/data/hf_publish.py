"""Declarative Hugging Face dataset curation recipes, Dataset Cards & cryptographic provenance publishing.

Layer 2 pure-Python utilities (zero `torch`/`jax` hard imports) for organizing and publishing
curated, cryptographically provenanced public pretraining corpora to `https://huggingface.co/OSAILABS`.
"""

from __future__ import annotations

import ast
import importlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from model1.common.config import BaseConfig
from model1.common.manifest import DataManifest, ShardEntry
from model1.data.provenance import (
    ProvenanceLedger,
    sha256_file,
)


@dataclass(frozen=True)
class HFUpstreamSource(BaseConfig):
    """One upstream Hugging Face dataset subset to stream, classify, deduplicate, and publish."""

    source_slug: str  # Short unique slug under target repo `data/<source_slug>/`
    repo_id: str  # Upstream HF dataset ID, e.g. "nvidia/Nemotron-Pretraining-Specialized-v1"
    target_repo: str  # Destination OSAI Labs repo, e.g. "OSAILABS/model1-pretrain-math"
    domain: str  # math | code | science | web | agents
    file_patterns: tuple[str, ...]  # Glob patterns matching upstream repo files (parquet/jsonl)
    default_license: str = "cc-by-4.0"
    revision: str = "main"  # Resolved to exact commit SHA at curation time for strict provenance
    text_column: str = "text"
    messages_column: str = "messages"
    doc_id_column: str = "uuid"
    license_column: str = "license"
    eval_holdout_mod: int = 100  # 1% deterministic eval holdout before scoring (0 disables)
    min_chars: int = 160
    max_chars: int = 120_000
    shard_start: int | None = None  # Optional inclusive slice start into sorted matched shards
    shard_end: int | None = None  # Optional exclusive slice end into sorted matched shards
    max_shards: int | None = None  # Optional cap for pilot / fast validation runs
    # Coarse quality thresholds (calibrated for model1-quality-classifier-v1/v4)
    tier_s_min_edu: float = 3.60
    tier_s_max_nll: float = 2.00
    tier_s_min_ic_drop: float = 0.05
    tier_s_max_p_trivia: float = 0.15
    tier_s_max_boil_frac: float = 0.30
    tier_s_max_p_slop: float = 0.35
    tier_a_min_edu: float = 2.85
    tier_a_max_nll: float = 2.35
    tier_a_max_p_trivia: float = 0.22
    tier_a_max_boil_frac: float = 0.40
    tier_a_max_p_slop: float = 0.55
    min_nll: float = 0.35


@dataclass(frozen=True)
class HFCurationRecipe(BaseConfig):
    """Declarative multi-source Hugging Face curation & publishing recipe for `OSAILABS`."""

    recipe_name: str = "osailabs-nemotron-v1"
    hf_org: str = "OSAILABS"
    classifier_repo_id: str = "OSAILABS/model1-quality-classifier-v1"
    classifier_revision: str = "main"
    private_repos: bool = False
    rows_per_output_shard: int = 32_768
    sources: tuple[HFUpstreamSource, ...] = field(default_factory=tuple)


def format_messages_plain(messages: Any) -> str:
    """Format a chat `messages` list into clean plain Markdown (no special chat tags).

    Scoring plain Markdown avoids special-token shortcuts in quality classifiers while
    preserving full reasoning, questions, and answers cleanly for pretraining corpora.
    """
    if isinstance(messages, str):
        s = messages.strip()
        if s.startswith("["):
            try:
                messages = json.loads(s)
            except Exception:
                try:
                    messages = ast.literal_eval(s)
                except Exception:
                    return s
        else:
            return s
    if not isinstance(messages, list):
        return ""

    parts: list[str] = []
    for turn in messages:
        if not isinstance(turn, dict):
            continue
        role = str(turn.get("role") or turn.get("from") or "user").strip().lower()
        if role in ("human", "user"):
            header = "### Prompt"
        elif role in ("assistant", "gpt", "model"):
            header = "### Response"
        elif role == "system":
            header = "### System"
        else:
            header = f"### {role.title()}"

        content = turn.get("content")
        if content is None:
            content = turn.get("value", "")
        if isinstance(content, list):
            content = "\n".join(
                str(item.get("text", item)) if isinstance(item, dict) else str(item)
                for item in content
            )
        body = str(content or "").strip()
        reasoning = str(turn.get("reasoning_content") or turn.get("thinking") or "").strip()
        if not body and not reasoning:
            continue
        if reasoning and reasoning not in body:
            body = f"**Reasoning:**\n{reasoning}\n\n**Answer:**\n{body}" if body else reasoning
        parts.append(f"{header}\n{body}")
    return "\n\n".join(parts)


def extract_row_text_and_meta(
    row: dict[str, Any],
    source: HFUpstreamSource,
    fallback_idx: int,
) -> tuple[str, str, str]:
    """Extract `(doc_id, text, license)` cleanly from a Parquet or JSONL upstream record."""
    raw_id = row.get(source.doc_id_column) or row.get("id") or row.get("doc_id")
    doc_id = str(raw_id).strip() if raw_id is not None and str(raw_id).strip() else f"{source.source_slug}:{fallback_idx}"

    raw_lic = row.get(source.license_column)
    if isinstance(raw_lic, list):
        lic = ",".join(str(x).strip() for x in raw_lic if str(x).strip()) or source.default_license
    elif raw_lic is not None and str(raw_lic).strip():
        lic = str(raw_lic).strip()
    else:
        lic = source.default_license

    text = ""
    if row.get(source.text_column):
        text = str(row[source.text_column]).strip()
    elif row.get(source.messages_column):
        text = format_messages_plain(row[source.messages_column])
    elif row.get("problem"):
        prob = str(row["problem"]).strip()
        sol = str(row.get("solution") or row.get("expected_answer") or "").strip()
        text = f"### Problem\n{prob}\n\n### Solution\n{sol}" if sol else prob
    elif row.get("question"):
        q = str(row["question"]).strip()
        a = str(row.get("answer") or row.get("response") or "").strip()
        text = f"### Question\n{q}\n\n### Answer\n{a}" if a else q
    elif row.get("prompt"):
        p = str(row["prompt"]).strip()
        r = str(row.get("response") or row.get("completion") or "").strip()
        text = f"### Prompt\n{p}\n\n### Response\n{r}" if r else p

    return doc_id, text, lic


def build_domain_manifest(
    *,
    dataset_name: str,
    version: str,
    repo_root: Path,
) -> DataManifest:
    """Build a content-addressed `DataManifest` over all Parquet shards under `repo_root/data/`."""
    import pyarrow.parquet as pq

    shards: list[ShardEntry] = []
    data_dir = repo_root / "data"
    for p in sorted(data_dir.rglob("*.parquet")):
        rel = p.relative_to(repo_root).as_posix()
        pf = pq.ParquetFile(p)
        num_rows = int(pf.metadata.num_rows)
        tok_total = 0
        if "tok_len" in pf.schema_arrow.names:
            col = pf.read(columns=["tok_len"]).column("tok_len")
            tok_total = int(sum(int(x) for x in col.to_pylist() if x is not None))
        shards.append(
            ShardEntry(
                uri=rel,
                sha256=sha256_file(p),
                num_tokens=tok_total,
                num_documents=num_rows,
                size_bytes=p.stat().st_size,
            )
        )
    return DataManifest(
        name=dataset_name,
        version=version,
        tokenizer_id="Qwen/Qwen4-35B-A3B",
        format="parquet",
        shards=tuple(shards),
    )


def build_hf_dataset_card(
    *,
    repo_id: str,
    domain: str,
    recipe_name: str,
    classifier_provenance: dict[str, str],
    source_reports: list[dict[str, Any]],
    licenses: list[str],
    ledger_record_ids: list[str],
) -> str:
    """Generate a Hugging Face YAML-frontmatter Dataset Card (`README.md`) with full provenance."""
    clean_licenses = sorted({lic.strip().lower() for lic in licenses if lic and lic.strip()})
    yaml_lic = clean_licenses[0] if len(clean_licenses) == 1 else "other"

    tot_scored = sum(int(r.get("docs_scored", 0)) for r in source_reports)
    tot_s = sum(int(r.get("kept_tier_s", 0)) for r in source_reports)
    tot_a = sum(int(r.get("kept_tier_a", 0)) for r in source_reports)
    tot_kept = tot_s + tot_a
    tot_dedup = sum(int(r.get("deduped_exact", 0)) for r in source_reports)
    tot_holdout = sum(int(r.get("held_out_eval_docs", 0)) for r in source_reports)
    tot_tok_s = sum(float(r.get("tier_s_tokens_m", 0.0)) for r in source_reports)
    tot_tok_a = sum(float(r.get("tier_a_tokens_m", 0.0)) for r in source_reports)

    configs_yaml_lines = [
        "configs:",
        "  - config_name: default",
        "    data_files:",
        "      - split: train",
        "        path: data/**/tier_*/*.parquet",
        "  - config_name: tier_s",
        "    data_files:",
        "      - split: train",
        "        path: data/**/tier_s/*.parquet",
        "  - config_name: tier_a",
        "    data_files:",
        "      - split: train",
        "        path: data/**/tier_a/*.parquet",
    ]
    for rep in source_reports:
        slug = str(rep["source_slug"])
        configs_yaml_lines.extend(
            [
                f"  - config_name: {slug}",
                "    data_files:",
                "      - split: train",
                f"        path: data/{slug}/tier_*/*.parquet",
            ]
        )

    source_table_rows = [
        "| Source Slug | Upstream HF Repo | Pinned Commit | Scored | Kept (S / A) | Tokens Kept | Mean Edu (All → Kept) | License |",
        "| :--- | :--- | :--- | ---: | ---: | ---: | :---: | :--- |",
    ]
    for rep in source_reports:
        slug = rep["source_slug"]
        up_repo = rep["upstream_repo_id"]
        up_sha = str(rep.get("upstream_revision", "unknown"))[:12]
        sc = int(rep.get("docs_scored", 0))
        ks = int(rep.get("kept_tier_s", 0))
        ka = int(rep.get("kept_tier_a", 0))
        tk = float(rep.get("tier_s_tokens_m", 0.0)) + float(rep.get("tier_a_tokens_m", 0.0))
        e_all = float(rep.get("mean_edu_all", 0.0))
        e_kept = float(rep.get("mean_edu_kept", 0.0))
        lic_str = str(rep.get("license", "unknown"))
        source_table_rows.append(
            f"| `{slug}` | [{up_repo}](https://huggingface.co/datasets/{up_repo}) | `{up_sha}` "
            f"| {sc:,} | {ks + ka:,} ({ks:,} / {ka:,}) | {tk:.2f}M | `{e_all:.2f} → {e_kept:.2f}` | `{lic_str}` |"
        )

    frontmatter = "\n".join(
        [
            "---",
            f"license: {yaml_lic}",
            "language:",
            "  - en",
            "  - multilingual",
            "task_categories:",
            "  - text-generation",
            "tags:",
            "  - osailabs",
            "  - model1",
            f"  - {domain}",
            "  - pretraining",
            "  - curated",
            "  - provenance",
            *configs_yaml_lines,
            "---",
        ]
    )

    body = f"""
# {repo_id}

Public, quality-curated **{domain}** pretraining corpus produced by **OSAI Labs** as part of the [`model1-recipe`](https://github.com/osailabs/model1-recipe) data pipeline.

## Summary Telemetry

- **Recipe:** `{recipe_name}`
- **Curated Documents Kept:** `{tot_kept:,}` / `{tot_scored:,}` scored (`Tier S`: `{tot_s:,}` / `{tot_tok_s:.2f}M` tok, `Tier A`: `{tot_a:,}` / `{tot_tok_a:.2f}M` tok)
- **Exact Duplicates Purged:** `{tot_dedup:,}`
- **Deterministic Eval Holdout Excluded:** `{tot_holdout:,}` documents (held out by `blake2b(doc_id)` hash *before* scoring — zero eval leakage)
- **Upstream Licenses Represented:** {", ".join(f"`{x}`" for x in clean_licenses) if clean_licenses else "`unknown`"} (exact per-row license preserved in every Parquet row under `license`)

## Upstream Sources & Provenance

{chr(10).join(source_table_rows)}

## Quality Classifier Provenance

- **Classifier Repo:** [{classifier_provenance.get("repo_id", "OSAILABS/model1-quality-classifier-v1")}](https://huggingface.co/{classifier_provenance.get("repo_id", "OSAILABS/model1-quality-classifier-v1")})
- **Pinned Classifier Revision:** `{classifier_provenance.get("revision", "unknown")}`
- **SafeTensors SHA-256:** `{classifier_provenance.get("weights_sha256", "unknown")}`

## Repository Organization & Verification

```text
README.md                        # Dataset card, configs, licenses, and telemetry
data/
  <source_slug>/
    tier_s/shard_00000.parquet   # Highest-signal Tier S Zstd Parquet shards
    tier_a/shard_00000.parquet   # High-value Tier A Zstd Parquet shards
provenance/
  manifest.json                  # Content-addressed shard manifest (SHA-256 per shard)
  ledger.json                    # Tamper-evident hash-chained provenance DAG
  curation_report.json           # Full per-source curation statistics
```

Every curation run appends content-addressed records (`{", ".join(ledger_record_ids[:6])}{"..." if len(ledger_record_ids) > 6 else ""}`) into `provenance/ledger.json`, verifiable offline with:

```bash
uv run model1-data verify-provenance --ledger provenance/ledger.json
```
"""
    return frontmatter + "\n" + body.lstrip()


def publish_curated_dataset_repo(
    *,
    local_repo_dir: Path,
    repo_id: str,
    private: bool = False,
    commit_message: str = "Publish curated OSAI Labs Model 1 dataset with provenance",
    token: str | None = None,
) -> str:
    """Verify the provenance ledger hash chain, then upload the curated dataset directory to HF."""
    ledger_path = local_repo_dir / "provenance" / "ledger.json"
    if ledger_path.exists():
        ledger = ProvenanceLedger.load(ledger_path)
        errors = ledger.verify()
        if errors:
            raise ValueError(f"Refusing to publish {repo_id}: provenance verification failed: {errors}")

    hf_hub = importlib.import_module("huggingface_hub")
    api = hf_hub.HfApi(token=token)
    api.create_repo(repo_id=repo_id, repo_type="dataset", private=private, exist_ok=True)
    api.upload_folder(
        folder_path=str(local_repo_dir),
        repo_id=repo_id,
        repo_type="dataset",
        commit_message=commit_message,
        ignore_patterns=["_tmp/*", "*.tmp"],
    )
    info = api.dataset_info(repo_id)
    return str(info.sha or "main")

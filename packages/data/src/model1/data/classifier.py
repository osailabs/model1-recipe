"""Distilled multi-head corpus value classifier (JAX-trained, NumPy/JAX runnable).

Predicts rich per-chunk curation signals distilled from open-weight teacher models:
  - `edu_score` (0..5 educational / technical density)
  - `data_value` (`dv` composite learnability + quality score)
  - `nll` & `ic_drop` (predicted teacher NLL and early-vs-late in-context NLL drop)
  - `content_type` (6 domain/quality classes)
  - `regime` (Goldilocks / Standard / Boilerplate / Incompressible)
"""

from __future__ import annotations

import hashlib
import importlib
import math
import re
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import numpy as np

from model1.common.config import BaseConfig
from model1.data.distill import TeacherSignalRow, compute_data_value
from model1.data.provenance import (
    ArtifactRef,
    ModelRef,
    ProvenanceLedger,
    ProvenanceRecord,
    ProvenanceStage,
    make_provenance_record,
    sha256_file,
)


class ContentType(StrEnum):
    """Canonical content-type taxonomy for corpus routing & reporting."""

    REASONING_COT = "Reasoning/CoT"
    MATH_STEM = "Math/STEM"
    CODE_SYSTEMS = "Code/Systems"
    SCIENCE_TEXTBOOK = "Science/Textbook"
    ENCYCLOPEDIC_PROSE = "Encyclopedic/Prose"
    TRIVIA_BOILERPLATE = "Trivia/Boilerplate"


class QualityRegime(StrEnum):
    """Information-theoretic learnability regimes."""

    GOLDILOCKS = "Goldilocks"
    STANDARD = "Standard"
    BOILERPLATE = "Boilerplate"
    INCOMPRESSIBLE = "Incompressible"


class QualityTier(StrEnum):
    """Sluice-box output tiers."""

    TIER_S = "S"  # Gold annealing / midtrain & highest-signal pretrain
    TIER_A = "A"  # High-value general pretrain
    DROP = "DROP"


CONTENT_TYPES: tuple[ContentType, ...] = tuple(ContentType)
QUALITY_REGIMES: tuple[QualityRegime, ...] = tuple(QualityRegime)
_CTYPE_TO_IDX: dict[str, int] = {c.value: i for i, c in enumerate(CONTENT_TYPES)}
_REGIME_TO_IDX: dict[str, int] = {r.value: i for i, r in enumerate(QUALITY_REGIMES)}
_WORD_RE = re.compile(r"[A-Za-z0-9_]+|[^\sA-Za-z0-9_]")


@dataclass(frozen=True)
class ChunkScore(BaseConfig):
    """Predicted quality & domain scores for a single text chunk."""

    edu_score: float
    data_value: float
    nll: float
    ic_drop: float
    content_type: ContentType
    regime: QualityRegime
    p_trivia: float
    tier: QualityTier = QualityTier.DROP


@dataclass(frozen=True)
class ClassifierConfig(BaseConfig):
    """Hyperparameters for the compact hashed-feature multi-head JAX corpus classifier."""

    model_name: str = "model1-sluice-classifier-v1"
    hf_repo_id: str | None = "OSAILABS/model1-sluice-classifier-v1"
    num_buckets: int = 4096
    embed_dim: int = 64
    hidden_dim: int = 128
    max_features_per_chunk: int = 256
    learning_rate: float = 3e-3
    weight_decay: float = 1e-4
    batch_size: int = 32
    epochs: int = 15
    seed: int = 42


@runtime_checkable
class CorpusScorer(Protocol):
    """Backend-agnostic protocol implemented by JAX distilled, external GPU, or bootstrap scorers."""

    model_ref: ModelRef

    def score_texts(self, texts: Sequence[str]) -> list[ChunkScore]:
        """Score a batch of text chunks."""
        ...


def _extract_hashed_features(
    text: str,
    *,
    num_buckets: int,
    max_features: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convert text into `(bucket_ids [M], mask [M], stats [8])` deterministically in NumPy."""
    tokens = _WORD_RE.findall(text.lower())
    n_tok = len(tokens)
    feats: list[str] = []
    # Unigrams + bigrams up to max_features
    for i, tok in enumerate(tokens[: max_features // 2]):
        feats.append(f"1:{tok}")
        if i + 1 < n_tok:
            feats.append(f"2:{tok}_{tokens[i + 1]}")

    ids = np.zeros((max_features,), dtype=np.int32)
    mask = np.zeros((max_features,), dtype=np.float32)
    for idx, feat in enumerate(feats[:max_features]):
        h = int.from_bytes(hashlib.blake2b(feat.encode("utf-8"), digest_size=4).digest(), "little")
        ids[idx] = h % num_buckets
        mask[idx] = 1.0

    # Lightweight lexical/structural statistics (invariant to hash collisions)
    n_chars = max(1, len(text))
    alpha_ratio = sum(ch.isalpha() for ch in text) / n_chars
    digit_ratio = sum(ch.isdigit() for ch in text) / n_chars
    sym_ratio = sum(ch in "{}[]();:=+-*/<>\\" for ch in text) / n_chars
    upper_ratio = sum(ch.isupper() for ch in text) / n_chars
    uniq_ratio = len(set(tokens)) / max(1, n_tok)
    line_count = text.count("\n") + 1
    avg_line_len = min(1.0, (n_chars / line_count) / 120.0)
    log_len = min(1.0, math.log1p(n_chars) / 10.0)
    stats = np.array(
        [
            alpha_ratio,
            digit_ratio,
            sym_ratio,
            upper_ratio,
            uniq_ratio,
            min(1.0, line_count / 100.0),
            avg_line_len,
            log_len,
        ],
        dtype=np.float32,
    )
    return ids, mask, stats


def _featurize_batch(
    texts: Sequence[str], cfg: ClassifierConfig
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    b_size = len(texts)
    ids = np.zeros((b_size, cfg.max_features_per_chunk), dtype=np.int32)
    mask = np.zeros((b_size, cfg.max_features_per_chunk), dtype=np.float32)
    stats = np.zeros((b_size, 8), dtype=np.float32)
    for i, t in enumerate(texts):
        ids[i], mask[i], stats[i] = _extract_hashed_features(
            t, num_buckets=cfg.num_buckets, max_features=cfg.max_features_per_chunk
        )
    return ids, mask, stats


def _np_layer_norm(x: np.ndarray, w: np.ndarray, b: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    mean = np.mean(x, axis=-1, keepdims=True)
    var = np.mean((x - mean) ** 2, axis=-1, keepdims=True)
    return (x - mean) / np.sqrt(var + eps) * w + b


def _np_softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    ex = np.exp(shifted)
    return ex / np.sum(ex, axis=-1, keepdims=True)


class DistilledCorpusClassifier:
    """Fast multi-head corpus quality classifier trained in JAX and runnable in NumPy or JAX."""

    def __init__(
        self,
        cfg: ClassifierConfig,
        weights: dict[str, np.ndarray],
        *,
        weights_sha256: str = "",
    ) -> None:
        self.cfg = cfg
        self.weights = {k: np.asarray(v, dtype=np.float32) for k, v in weights.items()}
        self.model_ref = ModelRef(
            model_id=cfg.hf_repo_id or cfg.model_name,
            revision="local",
            weights_sha256=weights_sha256,
            role="classifier",
        )

    def _forward_numpy(
        self, ids: np.ndarray, mask: np.ndarray, stats: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        w = self.weights
        emb = w["emb"][ids]  # [B, M, E]
        denom = np.maximum(np.sum(mask, axis=1, keepdims=True), 1.0)
        pooled = np.sum(emb * mask[..., None], axis=1) / denom  # [B, E]
        x = np.concatenate([pooled, stats], axis=-1)  # [B, E + 8]
        h = _np_layer_norm(x @ w["w1"] + w["b1"], w["ln1_w"], w["ln1_b"])
        h = h / (1.0 + np.exp(-h))  # SiLU
        h2 = _np_layer_norm(h @ w["w2"] + w["b2"], w["ln2_w"], w["ln2_b"])
        h = h + h2 / (1.0 + np.exp(-h2))
        reg_out = h @ w["w_reg"] + w["b_reg"]  # [B, 4]: edu, dv, nll, ic_drop
        ctype_logits = h @ w["w_ctype"] + w["b_ctype"]  # [B, 6]
        regime_logits = h @ w["w_regime"] + w["b_regime"]  # [B, 4]
        return reg_out, ctype_logits, regime_logits

    def score_texts(self, texts: Sequence[str]) -> list[ChunkScore]:
        if not texts:
            return []
        ids, mask, stats = _featurize_batch(texts, self.cfg)
        reg_out, ctype_logits, regime_logits = self._forward_numpy(ids, mask, stats)
        ctype_probs = _np_softmax(ctype_logits)
        regime_idx = np.argmax(regime_logits, axis=-1)
        ctype_idx = np.argmax(ctype_probs, axis=-1)
        trivia_col = _CTYPE_TO_IDX[ContentType.TRIVIA_BOILERPLATE.value]

        scores: list[ChunkScore] = []
        for i in range(len(texts)):
            edu = float(np.clip(reg_out[i, 0], 0.0, 5.0))
            dv = float(reg_out[i, 1])
            nll = float(max(0.0, reg_out[i, 2]))
            ic_drop = float(reg_out[i, 3])
            scores.append(
                ChunkScore(
                    edu_score=edu,
                    data_value=dv,
                    nll=nll,
                    ic_drop=ic_drop,
                    content_type=CONTENT_TYPES[int(ctype_idx[i])],
                    regime=QUALITY_REGIMES[int(regime_idx[i])],
                    p_trivia=float(ctype_probs[i, trivia_col]),
                )
            )
        return scores

    def save(self, path: Path) -> ArtifactRef:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, Any] = {"config_yaml": np.array(self.cfg.to_yaml())}
        for k, v in self.weights.items():
            payload[f"w__{k}"] = np.asarray(v, dtype=np.float32)
        np.savez_compressed(path, **payload)
        digest = sha256_file(path)
        self.model_ref = ModelRef(
            model_id=self.model_ref.model_id,
            revision=self.model_ref.revision,
            weights_sha256=digest,
            role="classifier",
        )
        return ArtifactRef(
            name=path.name,
            uri=str(path),
            sha256=digest,
            format="ckpt_npz",
            num_records=1,
            size_bytes=path.stat().st_size,
        )

    @classmethod
    def load(cls, path: Path) -> DistilledCorpusClassifier:
        data = np.load(path, allow_pickle=False)
        cfg = ClassifierConfig.from_yaml(str(data["config_yaml"].item()))
        weights = {k.removeprefix("w__"): np.asarray(data[k], dtype=np.float32) for k in data.files if k.startswith("w__")}
        return cls(cfg=cfg, weights=weights, weights_sha256=sha256_file(path))


def train_distilled_classifier_jax(
    rows: Sequence[TeacherSignalRow],
    cfg: ClassifierConfig,
    *,
    output_path: Path | None = None,
    input_artifacts: Sequence[ArtifactRef] = (),
    parent_ids: Sequence[str] = (),
    ledger: ProvenanceLedger | None = None,
) -> tuple[DistilledCorpusClassifier, dict[str, float], ProvenanceRecord | None, ProvenanceLedger | None]:
    """Train a compact multi-head corpus value classifier in JAX from teacher signal rows.

    Lazily imports `jax` and `optax` so core CPU installs stay framework-light.
    """
    if not rows:
        raise ValueError("Cannot train classifier on an empty TeacherSignalRow dataset")

    try:
        jax = importlib.import_module("jax")
        jnp = importlib.import_module("jax.numpy")
        optax = importlib.import_module("optax")
    except ModuleNotFoundError as exc:
        raise ImportError(
            "JAX and Optax are required to train DistilledCorpusClassifier. "
            "Install with `uv sync --extra jax-cpu` (or jax-cuda / jax-tpu)."
        ) from exc

    ids_np, mask_np, stats_np = _featurize_batch([r.text for r in rows], cfg)
    y_reg_np = np.array(
        [[r.edu_score, r.data_value, r.nll, r.ic_drop] for r in rows], dtype=np.float32
    )
    y_ctype_np = np.array(
        [_CTYPE_TO_IDX.get(r.content_type, _CTYPE_TO_IDX[ContentType.ENCYCLOPEDIC_PROSE.value]) for r in rows],
        dtype=np.int32,
    )
    y_regime_np = np.array(
        [_REGIME_TO_IDX.get(r.regime, _REGIME_TO_IDX[QualityRegime.STANDARD.value]) for r in rows],
        dtype=np.int32,
    )

    key = jax.random.PRNGKey(cfg.seed)
    ks = jax.random.split(key, 6)
    in_dim = cfg.embed_dim + 8
    h_dim = cfg.hidden_dim
    params: dict[str, Any] = {
        "emb": jax.random.normal(ks[0], (cfg.num_buckets, cfg.embed_dim), dtype=jnp.float32) * 0.05,
        "w1": jax.random.normal(ks[1], (in_dim, h_dim), dtype=jnp.float32) / math.sqrt(float(in_dim)),
        "b1": jnp.zeros((h_dim,), dtype=jnp.float32),
        "ln1_w": jnp.ones((h_dim,), dtype=jnp.float32),
        "ln1_b": jnp.zeros((h_dim,), dtype=jnp.float32),
        "w2": jax.random.normal(ks[2], (h_dim, h_dim), dtype=jnp.float32) / math.sqrt(float(h_dim)),
        "b2": jnp.zeros((h_dim,), dtype=jnp.float32),
        "ln2_w": jnp.ones((h_dim,), dtype=jnp.float32),
        "ln2_b": jnp.zeros((h_dim,), dtype=jnp.float32),
        "w_reg": jax.random.normal(ks[3], (h_dim, 4), dtype=jnp.float32) * 0.02,
        "b_reg": jnp.zeros((4,), dtype=jnp.float32),
        "w_ctype": jax.random.normal(ks[4], (h_dim, len(CONTENT_TYPES)), dtype=jnp.float32) * 0.02,
        "b_ctype": jnp.zeros((len(CONTENT_TYPES),), dtype=jnp.float32),
        "w_regime": jax.random.normal(ks[5], (h_dim, len(QUALITY_REGIMES)), dtype=jnp.float32) * 0.02,
        "b_regime": jnp.zeros((len(QUALITY_REGIMES),), dtype=jnp.float32),
    }

    def _ln(x: Any, w: Any, b: Any) -> Any:
        mean = jnp.mean(x, axis=-1, keepdims=True)
        var = jnp.mean((x - mean) ** 2, axis=-1, keepdims=True)
        return (x - mean) * jax.lax.rsqrt(var + 1e-6) * w + b

    def loss_fn(p: dict[str, Any], b_ids: Any, b_mask: Any, b_stats: Any, yr: Any, yc: Any, yg: Any) -> Any:
        emb = p["emb"][b_ids]
        denom = jnp.maximum(jnp.sum(b_mask, axis=1, keepdims=True), 1.0)
        pooled = jnp.sum(emb * b_mask[..., None], axis=1) / denom
        x = jnp.concatenate([pooled, b_stats], axis=-1)
        h = jax.nn.silu(_ln(x @ p["w1"] + p["b1"], p["ln1_w"], p["ln1_b"]))
        h = h + jax.nn.silu(_ln(h @ p["w2"] + p["b2"], p["ln2_w"], p["ln2_b"]))
        pred_reg = h @ p["w_reg"] + p["b_reg"]
        ctype_logits = h @ p["w_ctype"] + p["b_ctype"]
        regime_logits = h @ p["w_regime"] + p["b_regime"]

        reg_loss = jnp.mean((pred_reg - yr) ** 2)
        c_loss = jnp.mean(optax.softmax_cross_entropy_with_integer_labels(ctype_logits, yc))
        g_loss = jnp.mean(optax.softmax_cross_entropy_with_integer_labels(regime_logits, yg))
        return reg_loss + 0.5 * c_loss + 0.5 * g_loss

    tx = optax.adamw(learning_rate=cfg.learning_rate, weight_decay=cfg.weight_decay)
    opt_state = tx.init(params)

    @jax.jit
    def step_fn(p: Any, st: Any, b_ids: Any, b_mask: Any, b_stats: Any, yr: Any, yc: Any, yg: Any) -> tuple[Any, Any, Any]:
        loss, grads = jax.value_and_grad(loss_fn)(p, b_ids, b_mask, b_stats, yr, yc, yg)
        updates, new_st = tx.update(grads, st, p)
        return optax.apply_updates(p, updates), new_st, loss

    n_rows = len(rows)
    rng = np.random.default_rng(cfg.seed)
    first_loss: float | None = None
    final_loss = 0.0

    for _epoch in range(cfg.epochs):
        perm = rng.permutation(n_rows)
        for start in range(0, n_rows, cfg.batch_size):
            sl = perm[start : start + cfg.batch_size]
            params, opt_state, loss_val = step_fn(
                params,
                opt_state,
                jnp.asarray(ids_np[sl]),
                jnp.asarray(mask_np[sl]),
                jnp.asarray(stats_np[sl]),
                jnp.asarray(y_reg_np[sl]),
                jnp.asarray(y_ctype_np[sl]),
                jnp.asarray(y_regime_np[sl]),
            )
            lv = float(loss_val)
            if first_loss is None:
                first_loss = lv
            final_loss = lv

    np_weights = {k: np.asarray(v, dtype=np.float32) for k, v in params.items()}
    model = DistilledCorpusClassifier(cfg=cfg, weights=np_weights)
    metrics = {
        "initial_loss": round(first_loss if first_loss is not None else 0.0, 6),
        "final_loss": round(final_loss, 6),
        "num_train_examples": float(n_rows),
    }

    outputs: tuple[ArtifactRef, ...] = ()
    if output_path is not None:
        outputs = (model.save(output_path),)

    rec: ProvenanceRecord | None = None
    new_ledger = ledger
    if output_path is not None or ledger is not None:
        rec = make_provenance_record(
            stage=ProvenanceStage.CLASSIFIER_TRAIN,
            name=cfg.model_name,
            parent_ids=tuple(parent_ids),
            model_refs=(model.model_ref,),
            config_snapshot=cfg.to_dict(),
            inputs=tuple(input_artifacts),
            outputs=outputs,
            metrics=metrics,
        )
        if ledger is not None:
            new_ledger = ledger.append(rec)

    return model, metrics, rec, new_ledger


class HeuristicBootstrapScorer:
    """Zero-dependency deterministic bootstrap scorer for tests & cold-start sanity checks."""

    def __init__(self, name: str = "model1-bootstrap-scorer-v0") -> None:
        self.model_ref = ModelRef(model_id=name, revision="builtin", role="classifier")

    def score_texts(self, texts: Sequence[str]) -> list[ChunkScore]:
        results: list[ChunkScore] = []
        for text in texts:
            low = text.lower()
            tokens = _WORD_RE.findall(low)
            n_tok = max(1, len(tokens))
            uniq_ratio = len(set(tokens)) / n_tok
            sym_ratio = sum(ch in "{}[]();:=+-*/<>\\" for ch in text) / max(1, len(text))

            is_html_spam = ("<!doctype html" in low or "<html" in low or "color0rgb" in low)
            is_code = any(k in low for k in ("def ", "class ", "return ", "import ", "fn ", "theorem "))
            is_math = any(k in low for k in ("theorem", "lemma", "proof", "integral", "\\frac", "equation"))
            is_reasoning = any(k in low for k in ("therefore", "step 1", "step 2", "reasoning", "hence"))

            if is_html_spam or uniq_ratio < 0.22:
                ctype = ContentType.TRIVIA_BOILERPLATE
                regime = QualityRegime.BOILERPLATE
                edu = 0.6
                nll = 0.45
                ic_drop = -0.20
                p_trivia = 0.90
            elif uniq_ratio > 0.96 and n_tok > 25 and not (is_code or is_math):
                ctype = ContentType.TRIVIA_BOILERPLATE
                regime = QualityRegime.INCOMPRESSIBLE
                edu = 1.0
                nll = 4.4
                ic_drop = -0.10
                p_trivia = 0.70
            elif is_reasoning and (is_math or is_code):
                ctype = ContentType.REASONING_COT
                regime = QualityRegime.GOLDILOCKS
                edu = 4.5
                nll = 1.35
                ic_drop = 1.45
                p_trivia = 0.02
            elif is_code:
                ctype = ContentType.CODE_SYSTEMS
                regime = QualityRegime.GOLDILOCKS
                edu = 4.2
                nll = 1.45
                ic_drop = 1.15
                p_trivia = 0.03
            elif is_math:
                ctype = ContentType.MATH_STEM
                regime = QualityRegime.GOLDILOCKS
                edu = 4.3
                nll = 1.40
                ic_drop = 1.20
                p_trivia = 0.03
            elif sym_ratio > 0.04 or n_tok >= 20:
                ctype = ContentType.SCIENCE_TEXTBOOK
                regime = QualityRegime.STANDARD
                edu = 3.6
                nll = 1.85
                ic_drop = 0.55
                p_trivia = 0.08
            else:
                ctype = ContentType.ENCYCLOPEDIC_PROSE
                regime = QualityRegime.STANDARD
                edu = 2.8
                nll = 2.10
                ic_drop = 0.20
                p_trivia = 0.25

            dv = compute_data_value(
                edu_score=edu, nll=nll, ic_drop=ic_drop, p_trivia=p_trivia, regime=regime.value
            )
            results.append(
                ChunkScore(
                    edu_score=edu,
                    data_value=dv,
                    nll=nll,
                    ic_drop=ic_drop,
                    content_type=ctype,
                    regime=regime,
                    p_trivia=p_trivia,
                )
            )
        return results

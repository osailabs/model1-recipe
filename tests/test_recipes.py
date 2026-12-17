"""Validates all official recipes, config round-tripping, and eval submodule paths."""

from __future__ import annotations

from pathlib import Path

import pytest

from model1.common.backend import Backend, Framework, detect_available_backends
from model1.data import SluiceConfig, StageMixConfig
from model1.evals import EVAL_SUBMODULES, resolve_eval_submodule
from model1.pretrain import PretrainConfig

REPO_ROOT = Path(__file__).resolve().parent.parent
RECIPES_DIR = REPO_ROOT / "recipes"


@pytest.mark.parametrize(
    ("recipe_rel", "expected_backend", "min_params", "max_params"),
    [
        ("model1_nano_p150a/pretrain.yaml", Backend.TT, 100_000_000, 200_000_000),
        ("model1_small_blackwell/pretrain.yaml", Backend.CUDA, 450_000_000, 650_000_000),
        ("model1_small_tpu/pretrain.yaml", Backend.TPU, 1_100_000_000, 1_500_000_000),
    ],
)
def test_official_pretrain_recipes_parse_and_roundtrip(
    recipe_rel: str,
    expected_backend: Backend,
    min_params: int,
    max_params: int,
) -> None:
    cfg = PretrainConfig.from_yaml(RECIPES_DIR / recipe_rel)
    assert cfg.train.framework == Framework.JAX
    assert cfg.train.backend == expected_backend
    assert cfg.train.hf_publish_repo is not None
    assert cfg.train.hf_publish_repo.startswith("OSAILABS/")

    total_params, active_params = cfg.model.estimate_params()
    assert total_params == active_params
    assert min_params <= total_params <= max_params

    # Normalized data mixture weights sum to 1.0
    weights = cfg.data.normalized_weights()
    assert sum(weights.values()) == pytest.approx(1.0)

    # YAML round-trip preserves exact equality
    roundtripped = PretrainConfig.from_yaml(cfg.to_yaml())
    assert roundtripped == cfg


def test_unknown_config_key_raises() -> None:
    with pytest.raises(ValueError, match="Unknown field"):
        PretrainConfig.from_dict({"typo_field": 123})


def test_eval_submodules_present() -> None:
    for name in EVAL_SUBMODULES:
        path = resolve_eval_submodule(name, REPO_ROOT)
        assert path.exists(), f"Missing eval submodule directory: {path}"


def test_backend_detection_always_has_numpy_cpu() -> None:
    devices = detect_available_backends()
    assert any(d.backend == Backend.CPU and d.framework == Framework.NUMPY for d in devices)


def test_official_data_recipes_parse_and_roundtrip() -> None:
    sluice_cfg = SluiceConfig.from_yaml(RECIPES_DIR / "data" / "sluice_default.yaml")
    assert SluiceConfig.from_yaml(sluice_cfg.to_yaml()) == sluice_cfg

    for name in ("mixer_stage1_pretrain.yaml", "mixer_stage2_anneal.yaml"):
        mix_cfg = StageMixConfig.from_yaml(RECIPES_DIR / "data" / name)
        assert StageMixConfig.from_yaml(mix_cfg.to_yaml()) == mix_cfg
        assert len(mix_cfg.domains) > 0

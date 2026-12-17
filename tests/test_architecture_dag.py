"""Tests enforcing the monorepo dependency DAG and PyTorch isolation rules."""

from __future__ import annotations

import importlib.util
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


def _load_layering_checker():
    spec = importlib.util.spec_from_file_location(
        "check_layering", REPO_ROOT / "tools" / "check_layering.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_repo_passes_layering_dag() -> None:
    checker = _load_layering_checker()
    violations = checker.check_repo_layering(REPO_ROOT)
    assert violations == [], f"Unexpected layering violations: {violations}"


def test_layering_checker_catches_upward_and_torch_imports(tmp_path: Path) -> None:
    checker = _load_layering_checker()

    bad_common = tmp_path / "packages" / "common" / "src" / "model1" / "common"
    bad_common.mkdir(parents=True)
    (bad_common / "bad.py").write_text(
        "import torch\nfrom model1.rl.config import RLConfig\n",
        encoding="utf-8",
    )

    violations = checker.check_repo_layering(tmp_path)
    assert len(violations) == 2
    assert any("must not import 'torch'" in v for v in violations)
    assert any("model1.common -> model1.rl" in v for v in violations)

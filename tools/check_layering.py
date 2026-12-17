"""AST-based import linter enforcing the model1-recipe monorepo dependency DAG.

Usage:
    uv run python tools/check_layering.py
"""

from __future__ import annotations

import ast
import sys
from pathlib import Path

# Allowed internal `model1.<pkg>` dependencies for every package in packages/ and stages/.
ALLOWED_INTERNAL_DEPS: dict[str, set[str]] = {
    # Layer 0
    "common": set(),
    # Layer 1
    "kernels": {"common"},
    # Layer 2
    "distributed": {"common"},
    "models": {"common", "kernels", "distributed"},
    "data": {"common"},
    "runtime": {"common", "kernels", "distributed", "models", "data"},
    "torch_bridge": {"common", "models"},
    # Layer 3 — shared capabilities
    "inference": {"common", "models", "torch_bridge"},
    "evals": {"common", "models", "inference"},
    # Layer 3 — research & training stages (isolated from each other!)
    "pretrain": {"common", "kernels", "distributed", "models", "data", "runtime"},
    "midtrain": {"common", "kernels", "distributed", "models", "data", "runtime"},
    "posttrain": {"common", "kernels", "distributed", "models", "data", "runtime"},
    "rl": {"common", "kernels", "distributed", "models", "data", "runtime", "inference", "evals"},
}

# Only these packages may import `torch` directly; core JAX packages stay torch-free.
TORCH_ALLOWED_PACKAGES: set[str] = {
    "torch_bridge",
    "kernels",
    "inference",
    "rl",
}


def _iter_package_sources(repo_root: Path) -> list[tuple[str, Path]]:
    results: list[tuple[str, Path]] = []
    for group in ("packages", "stages"):
        group_dir = repo_root / group
        if not group_dir.exists():
            continue
        for pkg_dir in sorted(group_dir.iterdir()):
            if not pkg_dir.is_dir():
                continue
            pkg_name = pkg_dir.name
            src_root = pkg_dir / "src" / "model1" / pkg_name
            if not src_root.exists():
                continue
            for py_file in sorted(src_root.rglob("*.py")):
                results.append((pkg_name, py_file))
    return results


def _extract_imports(py_file: Path) -> list[tuple[int, str]]:
    tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
    imports: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imports.append((node.lineno, alias.name))
        elif isinstance(node, ast.ImportFrom) and node.module:
            imports.append((node.lineno, node.module))
    return imports


def check_repo_layering(repo_root: Path) -> list[str]:
    """Return a list of architecture violation messages (empty means clean)."""
    violations: list[str] = []
    for pkg_name, py_file in _iter_package_sources(repo_root):
        rel = py_file.relative_to(repo_root)
        if pkg_name not in ALLOWED_INTERNAL_DEPS:
            violations.append(
                f"{rel}: unregistered package {pkg_name!r} — add it to ALLOWED_INTERNAL_DEPS"
            )
            continue

        allowed = ALLOWED_INTERNAL_DEPS[pkg_name] | {pkg_name}
        for lineno, module in _extract_imports(py_file):
            parts = module.split(".")
            top = parts[0]

            if top == "experiments":
                violations.append(
                    f"{rel}:{lineno}: core package {pkg_name!r} must not import from 'experiments'"
                )
            elif top == "torch" and pkg_name not in TORCH_ALLOWED_PACKAGES:
                violations.append(
                    f"{rel}:{lineno}: package {pkg_name!r} must not import 'torch' directly "
                    "(route PyTorch interop through model1.torch_bridge)"
                )
            elif top == "model1" and len(parts) >= 2:
                target = parts[1]
                if target not in allowed:
                    violations.append(
                        f"{rel}:{lineno}: disallowed dependency model1.{pkg_name} -> model1.{target} "
                        f"(allowed: {sorted(ALLOWED_INTERNAL_DEPS[pkg_name])})"
                    )
    return violations


def main() -> int:
    repo_root = Path(__file__).resolve().parent.parent
    violations = check_repo_layering(repo_root)
    if violations:
        print("Architecture layering violations found:", file=sys.stderr)
        for v in violations:
            print(f"  - {v}", file=sys.stderr)
        return 1
    print(
        f"Layering check passed ({len(ALLOWED_INTERNAL_DEPS)} packages verified, 0 violations)."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

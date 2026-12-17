"""Cross-backend kernel registry with automatic fallback to reference implementations."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from model1.common.backend import Backend, Framework


@dataclass(frozen=True)
class KernelSpec:
    """Metadata and callable for a registered op implementation."""

    op_name: str
    backend: Backend
    framework: Framework
    fn: Callable[..., Any]
    priority: int = 0
    dtypes: tuple[str, ...] = ("fp32", "bf16")
    description: str = ""


class KernelRegistry:
    """Dispatches named ops (e.g. 'rms_norm', 'causal_sdpa') to the best backend kernel."""

    def __init__(self) -> None:
        self._specs: dict[str, list[KernelSpec]] = {}

    def register(
        self,
        op_name: str,
        *,
        backend: Backend,
        framework: Framework,
        priority: int = 0,
        dtypes: tuple[str, ...] = ("fp32", "bf16"),
        description: str = "",
    ) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
        def decorator(fn: Callable[..., Any]) -> Callable[..., Any]:
            spec = KernelSpec(
                op_name=op_name,
                backend=backend,
                framework=framework,
                fn=fn,
                priority=priority,
                dtypes=dtypes,
                description=description,
            )
            self._specs.setdefault(op_name, []).append(spec)
            self._specs[op_name].sort(key=lambda s: s.priority, reverse=True)
            return fn

        return decorator

    def list_ops(self) -> list[str]:
        return sorted(self._specs.keys())

    def get_specs(self, op_name: str) -> list[KernelSpec]:
        return list(self._specs.get(op_name, ()))

    def resolve(
        self,
        op_name: str,
        *,
        backend: Backend = Backend.CPU,
        framework: Framework = Framework.JAX,
        allow_fallback: bool = True,
    ) -> KernelSpec:
        candidates = self._specs.get(op_name)
        if not candidates:
            raise KeyError(f"No kernel registered for op {op_name!r}")

        # 1. Exact backend + framework match
        for spec in candidates:
            if spec.backend == backend and spec.framework == framework:
                return spec

        if not allow_fallback:
            raise KeyError(
                f"No exact kernel for op={op_name!r}, backend={backend.value}, "
                f"framework={framework.value} (fallback disabled)"
            )

        # 2. Same framework on CPU (e.g. generic JAX impl running on TPU/CUDA/TT via XLA)
        for spec in candidates:
            if spec.backend == Backend.CPU and spec.framework == framework:
                return spec

        # 3. Pure NumPy reference fallback on CPU
        for spec in candidates:
            if spec.backend == Backend.CPU and spec.framework == Framework.NUMPY:
                return spec

        raise KeyError(
            f"No compatible kernel or fallback for op={op_name!r}, "
            f"backend={backend.value}, framework={framework.value}"
        )


GLOBAL_KERNEL_REGISTRY = KernelRegistry()


def register_kernel(
    op_name: str,
    *,
    backend: Backend,
    framework: Framework,
    priority: int = 0,
    dtypes: tuple[str, ...] = ("fp32", "bf16"),
    description: str = "",
) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """Register an op implementation in the global model1 kernel registry."""
    return GLOBAL_KERNEL_REGISTRY.register(
        op_name,
        backend=backend,
        framework=framework,
        priority=priority,
        dtypes=dtypes,
        description=description,
    )


def dispatch_kernel(
    op_name: str,
    *,
    backend: Backend = Backend.CPU,
    framework: Framework = Framework.JAX,
    allow_fallback: bool = True,
) -> Callable[..., Any]:
    """Resolve and return the best kernel callable for (op_name, backend, framework)."""
    return GLOBAL_KERNEL_REGISTRY.resolve(
        op_name,
        backend=backend,
        framework=framework,
        allow_fallback=allow_fallback,
    ).fn

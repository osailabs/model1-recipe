"""Accelerator backend & ML framework detection without hard-importing optional stacks."""

from __future__ import annotations

import importlib
from dataclasses import dataclass
from enum import StrEnum


class Backend(StrEnum):
    """Supported hardware execution backends."""

    CPU = "cpu"
    CUDA = "cuda"
    ROCM = "rocm"
    TPU = "tpu"
    TT = "tt"  # Tenstorrent (Blackhole p150a+, Wormhole, etc.)


class Framework(StrEnum):
    """Supported array / autodiff frontends."""

    JAX = "jax"
    TORCH = "torch"
    NUMPY = "numpy"


@dataclass(frozen=True)
class DeviceInfo:
    """Normalized description of a discovered compute device."""

    backend: Backend
    framework: Framework
    device_count: int
    device_kind: str


def _probe_jax() -> list[DeviceInfo]:
    try:
        jax = importlib.import_module("jax")
    except Exception:
        return []

    found: list[DeviceInfo] = []
    platform_map: dict[str, Backend] = {
        "cpu": Backend.CPU,
        "gpu": Backend.CUDA,
        "cuda": Backend.CUDA,
        "rocm": Backend.ROCM,
        "tpu": Backend.TPU,
        "tt": Backend.TT,
    }
    try:
        devices = jax.devices()
    except Exception:
        return []

    by_backend: dict[Backend, list[object]] = {}
    for dev in devices:
        platform = str(getattr(dev, "platform", "cpu")).lower()
        kind = str(getattr(dev, "device_kind", platform))
        if platform == "gpu" and "amd" in kind.lower():
            backend = Backend.ROCM
        else:
            backend = platform_map.get(platform, Backend.CPU)
        by_backend.setdefault(backend, []).append(dev)

    for backend, devs in by_backend.items():
        kind = str(getattr(devs[0], "device_kind", backend.value))
        found.append(
            DeviceInfo(
                backend=backend,
                framework=Framework.JAX,
                device_count=len(devs),
                device_kind=kind,
            )
        )
    return found


def _probe_torch() -> list[DeviceInfo]:
    try:
        torch = importlib.import_module("torch")
    except Exception:
        return []

    found: list[DeviceInfo] = []
    if hasattr(torch, "cuda") and torch.cuda.is_available():
        is_rocm = bool(getattr(getattr(torch, "version", None), "hip", None))
        backend = Backend.ROCM if is_rocm else Backend.CUDA
        count = int(torch.cuda.device_count())
        kind = str(torch.cuda.get_device_name(0)) if count > 0 else backend.value
        found.append(
            DeviceInfo(
                backend=backend,
                framework=Framework.TORCH,
                device_count=count,
                device_kind=kind,
            )
        )
    else:
        found.append(
            DeviceInfo(
                backend=Backend.CPU,
                framework=Framework.TORCH,
                device_count=1,
                device_kind="cpu",
            )
        )
    return found


def _probe_ttnn() -> list[DeviceInfo]:
    try:
        ttnn = importlib.import_module("ttnn")
    except Exception:
        return []

    count_fn = getattr(ttnn, "get_num_devices", None)
    try:
        count = int(count_fn()) if callable(count_fn) else 0
    except Exception:
        count = 0

    if count <= 0:
        return []
    return [
        DeviceInfo(
            backend=Backend.TT,
            framework=Framework.NUMPY,
            device_count=count,
            device_kind="tenstorrent-ttnn",
        )
    ]


def detect_available_backends() -> list[DeviceInfo]:
    """Probe installed runtimes and return available devices.

    Always includes a NumPy CPU fallback so reference tests can run anywhere.
    """
    discovered: list[DeviceInfo] = []
    discovered.extend(_probe_jax())
    discovered.extend(_probe_torch())
    discovered.extend(_probe_ttnn())
    discovered.append(
        DeviceInfo(
            backend=Backend.CPU,
            framework=Framework.NUMPY,
            device_count=1,
            device_kind="numpy-cpu",
        )
    )
    return discovered

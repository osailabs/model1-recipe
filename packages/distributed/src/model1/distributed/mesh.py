"""Logical device mesh specification shared across JAX (TPU/GPU/TT-XLA) and PyTorch."""

from __future__ import annotations

from dataclasses import dataclass

from model1.common.config import BaseConfig

AXIS_NAMES: tuple[str, ...] = ("dp", "fsdp", "cp", "tp", "ep", "pp")


@dataclass(frozen=True)
class MeshSpec(BaseConfig):
    """6D logical parallelism mesh spanning single-card runs up to large pods/clusters.

    Axes:
        dp:   Pure data parallelism (replicated weights)
        fsdp: Fully-sharded data parallelism (ZeRO-3 / FSDP sharding)
        cp:   Context / sequence parallelism (ring / Ulysses attention for long-context midtrain)
        tp:   Tensor parallelism (intra-node / fast interconnect)
        ep:   Expert parallelism (for MoE architectures)
        pp:   Pipeline parallelism
    """

    dp: int = 1
    fsdp: int = 1
    cp: int = 1
    tp: int = 1
    ep: int = 1
    pp: int = 1

    def __post_init__(self) -> None:
        for axis in AXIS_NAMES:
            val = getattr(self, axis)
            if val < 1:
                raise ValueError(f"Mesh axis {axis!r} must be >= 1, got {val}")

    @property
    def world_size(self) -> int:
        return self.dp * self.fsdp * self.cp * self.tp * self.ep * self.pp

    def shape(self) -> tuple[int, ...]:
        return (self.dp, self.fsdp, self.cp, self.tp, self.ep, self.pp)

    def active_axes(self) -> dict[str, int]:
        """Return only axes with size > 1 (or {'dp': 1} for single-device runs)."""
        active = {axis: getattr(self, axis) for axis in AXIS_NAMES if getattr(self, axis) > 1}
        return active if active else {"dp": 1}

    def validate_for_device_count(self, num_devices: int) -> None:
        if num_devices < 1:
            raise ValueError(f"num_devices must be >= 1, got {num_devices}")
        if self.world_size != num_devices:
            raise ValueError(
                f"MeshSpec world_size={self.world_size} ({self.active_axes()}) "
                f"does not match available devices={num_devices}"
            )

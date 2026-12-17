"""Layer 2 shared training runtime: precision policies, FP8 Muon, expert offloading & trainer configs."""

from model1.runtime.fp8_muon import (
    FP8_E4M3_MAG_TABLE,
    FP8_E4M3_MAX,
    FP8ArrayNumpy,
    FP8MuonConfig,
    dequantize_fp8_jax,
    dequantize_fp8_numpy,
    fp8_muon_step_jax,
    init_fp8_muon_param,
    materialize_fp8_muon_weight,
    newton_schulz_5_jax,
    physical_bytes_per_param,
    quantize_fp8_numpy,
    quantize_fp8_sr_jax,
)
from model1.runtime.offload import (
    ExpertOffloadStore,
    OffloadBudgetEstimate,
    OffloadMode,
    OffloadPolicy,
    OffloadTelemetry,
    estimate_moe_offload_budget,
    make_jax_offload_store,
)
from model1.runtime.precision import DtypeName, PrecisionPolicy
from model1.runtime.trainer import OptimizerConfig, ScheduleConfig, TrainLoopConfig

__all__ = [
    "FP8_E4M3_MAG_TABLE",
    "FP8_E4M3_MAX",
    "DtypeName",
    "ExpertOffloadStore",
    "FP8ArrayNumpy",
    "FP8MuonConfig",
    "OffloadBudgetEstimate",
    "OffloadMode",
    "OffloadPolicy",
    "OffloadTelemetry",
    "OptimizerConfig",
    "PrecisionPolicy",
    "ScheduleConfig",
    "TrainLoopConfig",
    "dequantize_fp8_jax",
    "dequantize_fp8_numpy",
    "estimate_moe_offload_budget",
    "fp8_muon_step_jax",
    "init_fp8_muon_param",
    "make_jax_offload_store",
    "materialize_fp8_muon_weight",
    "newton_schulz_5_jax",
    "physical_bytes_per_param",
    "quantize_fp8_numpy",
    "quantize_fp8_sr_jax",
]

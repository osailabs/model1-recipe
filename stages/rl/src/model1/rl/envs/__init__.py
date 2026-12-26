"""RLVR verifiers and multi-turn environment interfaces."""

from model1.rl.envs.kernel_fuzzer import generate_fuzzed_kernel_tasks
from model1.rl.envs.kernel_gym import (
    GPUHardwareProfile,
    KernelASTAuditResult,
    KernelGymVerifier,
    KernelTaskSpec,
    KernelVerifyResult,
    audit_kernel_source_ast,
    compute_kernel_reward,
    detect_gpu_hardware_profile,
    format_kernel_feedback,
    format_kernel_prompt,
)
from model1.rl.envs.kernel_tasks import (
    KERNEL_TASK_BANK,
    get_kernel_task,
    list_kernel_tasks,
)
from model1.rl.envs.protocol import RewardResult, Trajectory, Verifier
from model1.rl.envs.verifiers import (
    CompositeVerifier,
    LogicVerifier,
    MathVerifier,
    MCQVerifier,
    PythonCodeVerifier,
    detect_repetition_loop,
    extract_boxed,
    extract_final_math_answer,
    extract_mcq_letter,
    extract_python_code,
    has_valid_think_format,
    math_answers_equivalent,
    run_python_tests_sandboxed,
)

__all__ = [
    "KERNEL_TASK_BANK",
    "CompositeVerifier",
    "GPUHardwareProfile",
    "KernelASTAuditResult",
    "KernelGymVerifier",
    "KernelTaskSpec",
    "KernelVerifyResult",
    "LogicVerifier",
    "MCQVerifier",
    "MathVerifier",
    "PythonCodeVerifier",
    "RewardResult",
    "Trajectory",
    "Verifier",
    "audit_kernel_source_ast",
    "compute_kernel_reward",
    "detect_gpu_hardware_profile",
    "detect_repetition_loop",
    "extract_boxed",
    "extract_final_math_answer",
    "extract_mcq_letter",
    "extract_python_code",
    "format_kernel_feedback",
    "format_kernel_prompt",
    "generate_fuzzed_kernel_tasks",
    "get_kernel_task",
    "has_valid_think_format",
    "list_kernel_tasks",
    "math_answers_equivalent",
    "run_python_tests_sandboxed",
]

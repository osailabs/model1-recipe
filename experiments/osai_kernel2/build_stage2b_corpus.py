"""Stage-2b OSAI-Kernel-2 Continued-Pretraining Corpus Builder (~225-245M fresh tokens).

Builds a deterministic, strictly firewalled continued-pretraining corpus on top of
``EXP-0099`` (``kernel2_systems_200m_v1``), maximizing genuinely fresh unseen tokens across:
  - Fresh Zig ecosystem + compiler internals (60+ new repos + chunked >180KB compiler files)
  - Fresh Native CUDA / PTX / GPU compiler backends (LLVM NVPTX/MLIR, TritonGPU C++, XLA,
    TVM, TileLang, MatX, Warp, cuCollections, NVExec, NVBench, NVSHMEM, tiny-cuda-nn,
    moderngpu, bitsandbytes, causal-conv1d, mamba, flux, ginkgo, arrayfire, cutlass tests/docs,
    and chunked >180KB kernels)
  - Fresh Tenstorrent TT-Metalium (``tt-llk``, ``tt-mlir``, ``tt-metal`` models/perf/tt-train)
  - Fresh S/A-tier math (remaining unused verified ``primer_v1`` + fresh ``model1-pretrain-math``)
  - Fresh systems/algorithmic code (``model1-pretrain-code`` tier_s)
  - Fresh STEM/CS/systems science (``model1-pretrain-science`` tier_s)
  - Anti-forgetting Triton + fresh Web tier_s + Wave-2 replay
  - Optional ``--synth-jsonl`` blend slot (for live-verified synthetic CPT / repair data),
    including fast ``--repack-only`` blending into an already-built Stage-2b corpus.

Guarantees:
  - Byte-identical copy of all 6 frozen validation shards and ``val_domains`` metadata from
    ``--freeze-val-from`` (default: ``/home/riftuser/zeller_data/kernel2_systems_v1``).
  - Full ``FrozenValBlocklist`` + enhanced ``STAGE2B_SEALED_MARKERS`` (including all 12
    ``val``/``sealed`` task IDs & entrypoints from ``skill_tasks.py``) enforced at ingest,
    pre-write, and full decoded post-write shard audit.
  - Exact freshness tracking against ``--exp99-dir`` (default:
    ``/home/riftuser/zeller_data/kernel2_systems_200m_v1``), both per-domain at pack time and
    independently verified over decoded written train shards.
  - Leaves ``kernel2_systems_v1``, ``kernel2_systems_200m_v1``, and ``raw_repos/`` untouched
    (all new/expanded clones go into ``--raw-repos-stage2b-dir``).

All heavy dependencies (``tokenizers``, ``pyarrow``, ``huggingface_hub``, ``numpy``) are
lazily imported so this module stays CPU/CI-safe.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import random
import re
import shutil
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

import build_systems_corpus as bsc  # noqa: E402

LOGGER = logging.getLogger("build_stage2b_corpus")

DEFAULT_STAGE2B_OUTPUT_DIR = Path("/home/riftuser/zeller_data/kernel2_stage2b_250m_v1")
DEFAULT_EXP99_DIR = Path("/home/riftuser/zeller_data/kernel2_systems_200m_v1")
DEFAULT_FREEZE_VAL_DIR = Path("/home/riftuser/zeller_data/kernel2_systems_v1")
DEFAULT_RAW_REPOS_STAGE2B_DIR = Path("/home/riftuser/zeller_data/raw_repos_stage2b")
DEFAULT_SYNTH_JSONL = Path("/home/riftuser/zeller_data/k2_verified_synth_v1/verified_synth_midtrain.jsonl")

DEFAULT_STAGE2B_MAX_FILE_BYTES = 2 * 1024 * 1024  # Oversized clean code up to 2 MB is chunked.
DEFAULT_CHUNK_TARGET_BYTES = 96 * 1024
DEFAULT_CHUNK_MAX_BYTES = 128 * 1024
DEFAULT_CHUNK_MIN_BYTES = 1024
DEFAULT_STAGE2B_SINGLE_DOC_MAX_BYTES = 180 * 1024
DEFAULT_STAGE2B_CLONE_WORKERS = 12
DEFAULT_STAGE2B_HF_WORKERS = 8
DEFAULT_HF_SAMPLE_FACTOR_STAGE2B = 1.9

STAGE2B_DOMAIN_ORDER: tuple[str, ...] = (
    "zig",
    "cuda",
    "tt",
    "math",
    "code_systems",
    "science",
    "triton_replay",
    "web_replay",
    "synth_cpt",
)

DOMAIN_TARGETS_STAGE2B: dict[str, int] = {
    "zig": 42_000_000,
    "cuda": 55_000_000,
    "tt": 20_000_000,
    "math": 51_000_000,
    "code_systems": 28_000_000,
    "science": 17_000_000,
    "triton_replay": 6_000_000,
    "web_replay": 9_000_000,
}
WAVE2_BIN_REPLAY_TARGET_STAGE2B = 3_000_000
MAX_ZIG_REPLAY_FRAC = 0.30

# Hard fallback tuple of all 12 val/sealed task IDs, 8 CUDA entrypoints, and distinctive Zig symbols
# from skill_tasks.py; augmented dynamically whenever skill_tasks.py is importable.
_FALLBACK_SKILL_TASK_MARKERS: tuple[str, ...] = (
    "cuda_block_attn_res_val",
    "osai_inkling_bar_fwd_single",
    "cuda_gelu_tanh_residual_val",
    "osai_bias_gelu_tanh_res_fwd",
    "cuda_rope_half_split_val",
    "osai_rope_half_split_inplace",
    "cuda_message_gate_sealed",
    "osai_inkling_msggate_fwd",
    "cuda_engram_inject_sealed",
    "osai_inkling_engram_inject_fwd",
    "cuda_rmsnorm_bwd_fused_sealed",
    "osai_rmsnorm_bwd_ex",
    "zig_splitmix64_bpe_merge_val",
    "zig_softmax_logsumexp_val",
    "zig_roofline_analyzer_sealed",
    "zig_c_abi_ring_batcher_sealed",
    "cuda_fp8_kv_decode_val",
    "osai_fp8_kv_decode_fwd",
    "cuda_moe_scatter_combine_val",
    "osai_moe_scatter_combine_fwd",
    "bpemergestep",
    "logsoftmaxtopk",
    "analyzeroofline",
    "ringbatcher",
    "rooflineinput",
    "rooflinereport",
)

_EXTRA_SKIP_FILE_SUFFIXES: tuple[str, ...] = (
    ".translated.zig",
    "_generated.cu",
    "_generated.cuh",
    "_generated.cpp",
    "_generated.cc",
    "_generated.td",
    "_generated.py",
)

_EXTRA_SKIP_PATH_SUBSTRINGS: tuple[str, ...] = (
    "kernelmetainfo",
    "boringssl.translated",
    "cuda_ptx_generated",
    "cake",
    "_generated_",
    "inkling2",
)

_CHUNK_BOUNDARY_RE = re.compile(
    r"^(?:pub\s+(?:fn|const|struct|enum|union)|fn\s|__global__\s|__device__\s|"
    r"template\s*<|namespace\s|class\s|struct\s|def\s|async\s+def\s|"
    r"void\s|static\s|inline\s|extern\s|//\s*={4,}|##\s+)"
)

_SYSTEMS_CODE_STRONG_RE = re.compile(
    r"\b(?:__global__|__device__|__shared__|cudaMalloc|nvptx|ptx|sm_90|sm_100|warp|shfl|"
    r"cp\.async|mma\.sync|wgmma|tcgen05|triton|tl\.load|tl\.store|mlir|llvm|"
    r"std::atomic|memory_order|simd|avx|neon|__m256|__m512|uint4|bfloat16|fp8|e4m3|"
    r"malloc|mmap|io_uring|epoll|lock-free|ring buffer|cache line|cacheline|alignment|"
    r"arena|allocator|comptime|@Vector|@intCast|@ptrCast|extern \"C\"|ABI|"
    r"fenwick|segment tree|dijkstra|binary search|dynamic programming|memoization|"
    r"sparse matrix|gemm|matmul|fft|lu decomposition|cholesky|qr decomposition|"
    r"krylov|conjugate gradient|eigenvalue|jacobian|hessian|runge-kutta|rk4|"
    r"compiler|ast|lexer|parser|bytecode|register alloc|linker|elf|dwarf)\b",
    re.IGNORECASE,
)

_SYSTEMS_CODE_LANG_RE = re.compile(
    r"```(?:c|cpp|c\+\+|cuda|ptx|zig|rust|asm|llvm|mlir|python)\b|"
    r"#include\s*<|pub\s+fn\s|fn\s+\w+\s*\(|template\s*<|__global__",
    re.IGNORECASE,
)

_SCIENCE_KEEP_RE = re.compile(
    r"\b(?:algorithm|complexity|big-o|asymptotic|dynamic programming|graph theory|"
    r"computer architecture|cache|pipeline|branch prediction|memory hierarchy|simd|"
    r"gpu|parallel|distributed|concurrency|deadlock|synchronization|mutex|atomic|"
    r"compiler|operating system|virtual memory|page table|kernel|syscall|scheduler|"
    r"numerical|finite difference|finite element|spectral|fourier|fft|wavelet|"
    r"linear algebra|matrix|eigenvalue|singular value|svd|cholesky|condition number|"
    r"convex optimization|gradient descent|newton|lagrangian|kkt|simplex|linear program|"
    r"information theory|entropy|mutual information|kl divergence|shannon|huffman|"
    r"probability|markov|bayesian|monte carlo|stochastic|poisson|gaussian|variance|"
    r"differential equation|pde|ode|navier-stokes|laplacian|hamiltonian|maxwell|"
    r"electromagnetic|semiconductor|transistor|cmos|signal processing|nyquist|kalman|"
    r"quantum|tensor|topology|manifold|group theory|number theory|modular arithmetic|"
    r"cryptograph|elliptic curve|hash function|floating-point|ieee 754|quantization|"
    r"attention|transformer|backpropagation|neural network|loss function|regularization)\b",
    re.IGNORECASE,
)

_SCIENCE_REJECT_RE = re.compile(
    r"\b(?:clinical trial|patients?|placebo|carcinoma|tumor|chemotherapy|antibiotic|"
    r"hippocamp|synapt|receptor|gene expression|mrna|ribosom|chromosome|apoptosis|"
    r"pathogen|bacteri|virus|vaccine|pharmacol|metabolism|enzyme|biopsy|diagnos|"
    r"symptom|syndrome|epidemiol|tocopherol|cataract|surgical|orthopedic|cardiac|"
    r"dental|pediatric|dermatolog|psychiatric|schizophreni|alzheimer)\b",
    re.IGNORECASE,
)

_OCR_NOISE_RE = re.compile(r"\(cid:\d+\)|ï¬|â€|Ã[©¨ª«]")


def _load_stage2b_sealed_markers() -> tuple[str, ...]:
    markers: set[str] = {m.lower() for m in bsc.SEALED_BLOCKLIST_SUBSTRINGS}
    markers.update(m.lower() for m in _FALLBACK_SKILL_TASK_MARKERS)
    try:
        import skill_tasks  # type: ignore[import-not-found]

        for task in skill_tasks.list_tasks():
            if task.split in ("val", "sealed"):
                if task.task_id:
                    markers.add(task.task_id.lower())
                if task.entrypoint:
                    markers.add(task.entrypoint.lower())
                for sym in task.required_symbols:
                    # Skip short/generic symbols (e.g. CACHE_LINE, splitmix64) that occur widely in OS repos.
                    if sym.lower() in {
                        "bpemergestep",
                        "logsoftmaxtopk",
                        "analyzeroofline",
                        "ringbatcher",
                        "rooflineinput",
                        "rooflinereport",
                    }:
                        markers.add(sym.lower())
    except Exception as exc:
        LOGGER.warning("skill_tasks dynamic marker load unavailable (%s); using fallback tuple", exc)
    return tuple(sorted(markers))


STAGE2B_SEALED_MARKERS: tuple[str, ...] = _load_stage2b_sealed_markers()


def contains_sealed_marker_stage2b(*parts: str) -> str | None:
    for part in parts:
        if not part:
            continue
        low = part.lower()
        for marker in STAGE2B_SEALED_MARKERS:
            if marker in low:
                return marker
    return None


@dataclass(frozen=True)
class Stage2bRepoSpec:
    name: str
    domain: str
    url: str
    include_subdirs: tuple[str, ...]
    extensions: tuple[str, ...]
    min_bytes: int = 384
    max_bytes: int = DEFAULT_STAGE2B_MAX_FILE_BYTES
    sparse_ext_only: bool = False
    skip_subpaths: tuple[str, ...] = ()
    skip_path_substrings: tuple[str, ...] = ()
    prefix_match_subdirs: tuple[str, ...] = ()
    branch: str | None = None
    allow_third_party: bool = False
    priority: int = 2
    is_code: bool = True

    def to_base_spec(self) -> bsc.RepoSpec:
        return bsc.RepoSpec(
            name=self.name,
            domain=self.domain,
            url=self.url,
            include_subdirs=self.include_subdirs,
            extensions=self.extensions,
            min_bytes=self.min_bytes,
            max_bytes=self.max_bytes,
            sparse_ext_only=self.sparse_ext_only,
            skip_subpaths=self.skip_subpaths,
            skip_path_substrings=self.skip_path_substrings,
            prefix_match_subdirs=self.prefix_match_subdirs,
            branch=self.branch,
        )


@dataclass(frozen=True)
class Stage2bHfSpec:
    name: str
    domain: str
    repo_id: str
    filenames: tuple[str, ...]
    target_train_tokens: int
    list_prefix: str | None = None
    require_verified: bool = False
    prioritize_hard_tiers: bool = False
    filter_mode: str = "none"  # "none" | "code_systems" | "science_stem"
    exhaust_fresh: bool = False


@dataclass
class Stage2bAudit:
    sealed_hits_removed: int = 0
    duplicates_removed: int = 0
    frozen_val_filtered: int = 0
    exp99_seen_filtered_for_fresh: int = 0
    exp99_seen_kept_replay: int = 0
    skipped_undersized: int = 0
    skipped_oversized: int = 0
    skipped_generated_or_fixture: int = 0
    skipped_giant_table: int = 0
    skipped_non_utf8: int = 0
    skipped_empty: int = 0
    skipped_domain_quality: int = 0
    chunked_files: int = 0
    chunked_docs_emitted: int = 0
    wave2_val_filtered: int = 0
    wave2_sealed_filtered: int = 0
    synth_docs_loaded: int = 0
    synth_sealed_removed: int = 0
    synth_val_filtered: int = 0
    repo_status: dict[str, dict[str, Any]] = field(default_factory=dict)
    hf_source_stats: dict[str, dict[str, Any]] = field(default_factory=dict)


@dataclass
class Exp99SeenIndex:
    """Exact document index decoded from EXP-0099 train shards for freshness accounting."""

    source_dir: Path
    docs_indexed: int
    exact_shas: set[str]
    line_stripped_shas: set[str]
    token_shas: set[str]

    def is_seen(self, text: str, *, sha256: str = "", token_sha: str = "") -> bool:
        if token_sha and token_sha in self.token_shas:
            return True
        if sha256 and sha256 in self.exact_shas:
            return True
        if not text:
            return False
        _, body = bsc.strip_code_header(text)
        for cand in (text, body):
            if not cand:
                continue
            if bsc.sha256_text(cand.rstrip()) in self.exact_shas:
                return True
            if bsc.sha256_text(cand.strip()) in self.exact_shas:
                return True
            ls = bsc.normalize_line_stripped(cand)
            if ls and bsc.sha256_text(ls) in self.line_stripped_shas:
                return True
        return False

    def stats(self) -> dict[str, Any]:
        return {
            "source_dir": str(self.source_dir),
            "docs_indexed": self.docs_indexed,
            "exact_shas": len(self.exact_shas),
            "line_stripped_shas": len(self.line_stripped_shas),
            "token_shas": len(self.token_shas),
        }


# ===========================================================================
# Stage-2b Fresh Repository Catalog (cloned into raw_repos_stage2b/)
# ===========================================================================

def _zig_repo(name: str, slug: str, *, branch: str | None = None, priority: int = 2) -> Stage2bRepoSpec:
    return Stage2bRepoSpec(
        name=name,
        domain="zig",
        url=f"https://github.com/{slug}.git",
        include_subdirs=(),
        extensions=(".zig",),
        min_bytes=384,
        max_bytes=DEFAULT_STAGE2B_MAX_FILE_BYTES,
        sparse_ext_only=True,
        branch=branch,
        priority=priority,
    )


ZIG_REPOS_STAGE2B: tuple[Stage2bRepoSpec, ...] = (
    # Untouched subdirs of ziglang/zig (test/cases, test/link, test/standalone)
    Stage2bRepoSpec(
        name="zig_extra_tests",
        domain="zig",
        url="https://github.com/ziglang/zig.git",
        include_subdirs=("test/cases", "test/link", "test/standalone"),
        extensions=(".zig",),
        min_bytes=384,
        max_bytes=DEFAULT_STAGE2B_MAX_FILE_BYTES,
        priority=3,
    ),
    # High-signal real-world Zig systems, compilers, VMs, DBs, ML, networking, SIMD
    _zig_repo("syndica_sig", "Syndica/sig", priority=4),
    _zig_repo("cubyz", "PixelGuys/Cubyz", priority=3),
    _zig_repo("cyber_lang", "fubark/cyber", priority=4),
    _zig_repo("cosmic_zig", "fubark/cosmic", priority=3),
    _zig_repo("buzz_lang", "buzz-language/buzz", priority=4),
    _zig_repo("mlx_serve", "ddalcu/mlx-serve", priority=4),
    _zig_repo("z_ant", "ZantFoundation/Z-Ant", priority=4),
    _zig_repo("latticedb", "jeffhajewski/latticedb", priority=4),
    _zig_repo("xit_vcs", "xit-vcs/xit", priority=3),
    _zig_repo("haxy_vcs", "xit-vcs/haxy", priority=3),
    _zig_repo("pluto_os", "ZystemOS/pluto", priority=3),
    _zig_repo("mewz_os", "mewz-project/mewz", priority=3),
    _zig_repo("zen_os", "AndreaOrru/zen", priority=3),
    _zig_repo("ziggy_pydust", "spiraldb/ziggy-pydust", priority=3),
    _zig_repo("zware", "malcolmstill/zware", priority=4),
    _zig_repo("glsl_analyzer", "nolanderc/glsl_analyzer", priority=3),
    _zig_repo("zignal", "arrufat/zignal", priority=4),
    _zig_repo("yuku_toolchain", "yuku-toolchain/yuku", priority=3),
    _zig_repo("zlint", "DonIsaac/zlint", priority=3),
    _zig_repo("bold_linker", "kubkon/bold", priority=4),
    _zig_repo("zig_aio", "Cloudef/zig-aio", priority=4),
    _zig_repo("dida", "jamii/dida", priority=3),
    _zig_repo("imp_lang", "jamii/imp", priority=3),
    _zig_repo("kprotty_zap", "kprotty/zap", priority=3),
    _zig_repo("ziggy", "kristoff-it/ziggy", priority=3),
    _zig_repo("bork", "kristoff-it/bork", priority=2),
    _zig_repo("anyzig", "marler8997/anyzig", priority=3),
    _zig_repo("zigup", "marler8997/zigup", priority=3),
    _zig_repo("msvcup", "marler8997/msvcup", priority=2),
    _zig_repo("pgzx", "xataio/pgzx", priority=3),
    _zig_repo("zigar", "chung-leong/zigar", priority=3),
    _zig_repo("zigler", "E-xyza/zigler", priority=3),
    _zig_repo("the_algorithms_zig", "TheAlgorithms/Zig", priority=4),
    _zig_repo("zalgebra", "kooparse/zalgebra", priority=4),
    _zig_repo("zlm", "ziglibs/zlm", priority=4),
    _zig_repo("z2d", "vancluever/z2d", priority=3),
    _zig_repo("zig_regex", "tiehuis/zig-regex", priority=3),
    _zig_repo("mecha", "Hejsil/mecha", priority=3),
    _zig_repo("accelerated_zig_parser", "Validark/Accelerated-Zig-Parser", priority=4),
    _zig_repo("zigcoro", "rsepassi/zigcoro", priority=3),
    _zig_repo("tls_zig", "ianic/tls.zig", priority=3),
    _zig_repo("keylib", "r4gus/keylib", priority=3),
    _zig_repo("zbpf", "tw4452852/zbpf", priority=4),
    _zig_repo("odiff", "dmtrKovalenko/odiff", priority=3),
    _zig_repo("nullclaw", "nullclaw/nullclaw", priority=2),
    _zig_repo("nullhub", "nullclaw/nullhub", priority=2),
    _zig_repo("electrobun", "blackboardsh/electrobun", priority=2),
    _zig_repo("vercel_native", "vercel-labs/native", priority=2),
    _zig_repo("vercel_fx", "vercel-labs/fx", priority=2),
    _zig_repo("fizzy", "fizzyedit/fizzy", priority=2),
    _zig_repo("codedb", "justrach/codedb", priority=3),
    _zig_repo("nanoattention", "justrach/nanoattention", priority=4),
    _zig_repo("codegraff", "justrach/codegraff", priority=2),
    _zig_repo("nanobrew", "justrach/nanobrew", priority=2),
    _zig_repo("nanoui", "justrach/nanoui", priority=2),
    _zig_repo("merjs", "justrach/merjs", priority=2),
    _zig_repo("nanolight", "justrach/nanolight", priority=2),
    _zig_repo("prise", "rockorager/prise", priority=2),
    _zig_repo("zmx", "neurosnap/zmx", priority=2),
    _zig_repo("gooey", "duanebester/gooey", priority=2),
    _zig_repo("jok", "Jack-Ji/jok", priority=2),
    _zig_repo("delve_framework", "Interrupt/delve-framework", priority=2),
    _zig_repo("pkmn_engine", "pkmn/engine", priority=2),
    _zig_repo("zpdf", "Lulzx/zpdf", priority=2),
    _zig_repo("hevi", "Arnau478/hevi", priority=2),
    _zig_repo("ziex", "ziex-dev/ziex", priority=2),
    _zig_repo("zmpl", "jetzig-framework/zmpl", priority=2),
    _zig_repo("md4x", "unjs/md4x", priority=2),
    _zig_repo("zruby", "tenderlove/zruby", priority=2),
    _zig_repo("dt_zig", "so-dang-cool/dt", priority=2),
    _zig_repo("mtproto_zig", "sleep3r/mtproto.zig", priority=2),
    _zig_repo("zaudio", "zig-gamedev/zaudio", priority=2),
    _zig_repo("zmesh", "zig-gamedev/zmesh", priority=3),
    _zig_repo("zstbi", "zig-gamedev/zstbi", priority=2),
    _zig_repo("znoise", "zig-gamedev/znoise", priority=3),
    _zig_repo("zpool", "zig-gamedev/zpool", priority=3),
    _zig_repo("zjobs", "zig-gamedev/zjobs", priority=3),
    _zig_repo("zflecs", "zig-gamedev/zflecs", priority=2),
    _zig_repo("mach_dxcompiler", "hexops/mach-dxcompiler", priority=3),
    _zig_repo("mach_sysaudio", "hexops/mach-sysaudio", priority=2),
    _zig_repo("mach_ecs", "hexops/mach-ecs", priority=3),
    _zig_repo("mach_freetype", "hexops/mach-freetype", priority=2),
    _zig_repo("graffiti", "cztomsik/graffiti", priority=2),
    _zig_repo("zf", "natecraddock/zf", priority=2),
    _zig_repo("ziglua", "natecraddock/ziglua", priority=2),
    _zig_repo("sokol_zig", "floooh/sokol-zig", priority=2),
    _zig_repo("zvm", "tristanisham/zvm", priority=2),
    _zig_repo("toy_lang", "Vexu/toy-lang", priority=3),
    _zig_repo("zigzag", "meszmate/zigzag", priority=2),
    _zig_repo("revo", "if-not-nil/revo", priority=2),
    _zig_repo("ziggity", "simoarpe/ziggity", priority=2),
    _zig_repo("tyvm", "zackradisic/tyvm", priority=3),
    _zig_repo("shelly_alpm", "Seafoam-Labs/Shelly-ALPM", priority=2),
    _zig_repo("dockerc", "NilsIrl/dockerc", priority=2),
    _zig_repo("arcan", "letoram/arcan", priority=2),
    _zig_repo("gotta_go_fast", "ziglang/gotta-go-fast", priority=3),
    _zig_repo("poop", "andrewrk/poop", priority=3),
    _zig_repo("zig_protobuf", "Arwalk/zig-protobuf", priority=2),
    _zig_repo("evm_from_scratch", "w1nt3r-eth/evm-from-scratch", priority=2),
    _zig_repo("rheia", "lithdew/rheia", priority=2),
    _zig_repo("zedis", "barddoo/zedis", priority=2),
    _zig_repo("egres", "manishrjain/egres", priority=2),
    _zig_repo("gremlin_zig", "norma-core/gremlin.zig", priority=2),
    _zig_repo("ziggit", "hdresearch/ziggit", priority=2),
    _zig_repo("zagi", "mattzcarey/zagi", priority=2),
    _zig_repo("zul", "karlseguin/zul", priority=3),
    _zig_repo("zhp", "frmdstryr/zhp", priority=2),
    _zig_repo("zli", "xcaeser/zli", priority=2),
    _zig_repo("zig_okredis", "kristoff-it/zig-okredis", priority=2),
    _zig_repo("zig_webui", "webui-dev/zig-webui", priority=2),
    _zig_repo("neorex", "alexrlocke/neorex", priority=2),
    _zig_repo("wispterm", "xuzhougeng/wispterm", priority=2),
    _zig_repo("astroz", "ATTron/astroz", priority=2),
    _zig_repo("hys", "paulilaaso/hys", priority=2),
    _zig_repo("turboquant_wasm", "teamchong/turboquant-wasm", priority=2),
    _zig_repo("cursed_zig", "ghuntley/cursed", branch="zig", priority=2),
    _zig_repo("zinc", "zolotukhin/zinc", priority=2),
    _zig_repo("sushi_zig", "beamivalice/sushi", priority=2),
    _zig_repo("noctty", "amanthanvi/noctty", priority=2),
    _zig_repo("buz_zig", "jazzzooo/buz", priority=2),
    _zig_repo("kuri_zig", "justrach/kuri", priority=2),
)

CUDA_REPOS_STAGE2B: tuple[Stage2bRepoSpec, ...] = (
    # --- GPU Compilers (massive PTX/NVVM/MLIR/TritonGPU/XLA/TVM/TileLang signal) ---
    Stage2bRepoSpec(
        name="llvm_nvptx",
        domain="cuda",
        url="https://github.com/llvm/llvm-project.git",
        include_subdirs=(
            "llvm/lib/Target/NVPTX",
            "llvm/include/llvm/IR",
            "mlir/lib/Dialect/GPU",
            "mlir/lib/Dialect/Vector",
            "mlir/lib/Dialect/NVGPU",
            "mlir/lib/Conversion/GPUToNVVM",
            "mlir/lib/Conversion/VectorToLLVM",
            "mlir/lib/Conversion/NVGPUToNVVM",
            "mlir/include/mlir/Dialect/GPU",
            "mlir/include/mlir/Dialect/Vector",
            "mlir/include/mlir/Dialect/NVGPU",
            "mlir/lib/Target/LLVMIR/Dialect/NVVM",
        ),
        extensions=(".cpp", ".h", ".hpp", ".td"),
        min_bytes=512,
        priority=4,
    ),
    Stage2bRepoSpec(
        name="triton_compiler",
        domain="cuda",
        url="https://github.com/triton-lang/triton.git",
        include_subdirs=(
            "lib/Dialect/TritonGPU",
            "lib/Dialect/TritonNvidiaGPU",
            "include/triton/Dialect/TritonGPU",
            "include/triton/Dialect/TritonNvidiaGPU",
            "third_party/nvidia/lib",
            "lib/Conversion/TritonGPUToLLVM",
            "lib/Conversion/TritonToTritonGPU",
        ),
        extensions=(".cpp", ".h", ".hpp", ".td"),
        min_bytes=512,
        allow_third_party=True,
        priority=5,
    ),
    Stage2bRepoSpec(
        name="xla_gpu_compiler",
        domain="cuda",
        url="https://github.com/openxla/xla.git",
        include_subdirs=(
            "xla/backends/gpu/codegen",
            "xla/service/gpu",
            "xla/stream_executor/cuda",
        ),
        extensions=(".cc", ".h", ".hpp"),
        min_bytes=512,
        priority=4,
    ),
    Stage2bRepoSpec(
        name="llvm_nvptx_extra",
        domain="cuda",
        url="https://github.com/llvm/llvm-project.git",
        include_subdirs=(
            "llvm/lib/CodeGen",
            "llvm/lib/Transforms/Vectorize",
            "llvm/lib/Transforms/Scalar",
            "llvm/include/llvm/CodeGen",
            "mlir/lib/Dialect/Linalg",
            "mlir/lib/Dialect/SCF",
            "mlir/lib/Dialect/Affine",
            "mlir/lib/Dialect/MemRef",
            "mlir/lib/Dialect/Arith",
            "mlir/lib/Dialect/LLVMIR",
            "mlir/lib/Target/LLVMIR",
            "mlir/include/mlir/Dialect/LLVMIR",
        ),
        extensions=(".cpp", ".h", ".hpp", ".td"),
        min_bytes=512,
        priority=3,
    ),
    Stage2bRepoSpec(
        name="triton_compiler_extra",
        domain="cuda",
        url="https://github.com/triton-lang/triton.git",
        include_subdirs=(
            "lib/Dialect/Triton",
            "lib/Conversion",
            "lib/Analysis",
            "include/triton/Dialect",
            "include/triton/Analysis",
            "include/triton/Conversion",
            "third_party/nvidia/backend",
            "third_party/nvidia/include",
        ),
        extensions=(".cpp", ".h", ".hpp", ".td", ".py"),
        min_bytes=512,
        allow_third_party=True,
        priority=5,
    ),
    Stage2bRepoSpec(
        name="cudf_cuda_src",
        domain="cuda",
        url="https://github.com/rapidsai/cudf.git",
        include_subdirs=(
            "cpp/src/aggregation",
            "cpp/src/binaryop",
            "cpp/src/bitmask",
            "cpp/src/copying",
            "cpp/src/groupby",
            "cpp/src/hash",
            "cpp/src/join",
            "cpp/src/merge",
            "cpp/src/partitioning",
            "cpp/src/quantiles",
            "cpp/src/reductions",
            "cpp/src/rolling",
            "cpp/src/sort",
            "cpp/src/transform",
        ),
        extensions=(".cu", ".cuh", ".h", ".hpp"),
        min_bytes=512,
        priority=4,
    ),
    Stage2bRepoSpec(
        name="trtllm_extra",
        domain="cuda",
        url="https://github.com/NVIDIA/TensorRT-LLM.git",
        include_subdirs=(
            "cpp/tensorrt_llm/runtime",
            "cpp/tensorrt_llm/batch_manager",
            "cpp/tensorrt_llm/executor",
            "cpp/tensorrt_llm/modeling_v2",
        ),
        extensions=(".cpp", ".h", ".hpp", ".cu", ".cuh"),
        min_bytes=512,
        priority=3,
    ),
    Stage2bRepoSpec(
        name="pytorch_inductor",
        domain="cuda",
        url="https://github.com/pytorch/pytorch.git",
        include_subdirs=(
            "torch/_inductor/codegen",
            "torch/_inductor/kernel",
            "torch/_inductor/runtime",
            "torch/_inductor/fx_passes",
            "torch/_inductor/analysis",
        ),
        extensions=(".py", ".cpp", ".h", ".hpp"),
        min_bytes=512,
        priority=4,
    ),
    Stage2bRepoSpec(
        name="xla_gpu_extra",
        domain="cuda",
        url="https://github.com/openxla/xla.git",
        include_subdirs=(
            "xla/backends/gpu/runtime",
            "xla/backends/gpu/transforms",
            "xla/stream_executor",
        ),
        extensions=(".cc", ".h", ".hpp"),
        min_bytes=512,
        priority=3,
    ),
    Stage2bRepoSpec(
        name="cutlass_extra_v2",
        domain="cuda",
        url="https://github.com/NVIDIA/cutlass.git",
        include_subdirs=(
            "test/unit/conv",
            "test/unit/epilogue",
            "test/unit/transform",
            "test/unit/pipeline",
            "test/unit/cluster_launch",
            "tools/library",
        ),
        extensions=(".cu", ".cuh", ".h", ".hpp"),
        min_bytes=512,
        priority=4,
    ),
    Stage2bRepoSpec(
        name="tilelang",
        domain="cuda",
        url="https://github.com/tile-ai/tilelang.git",
        include_subdirs=("src",),
        extensions=(".cc", ".cpp", ".cu", ".cuh", ".h", ".hpp"),
        min_bytes=512,
        priority=5,
    ),
    # --- Fresh CUDA / PTX Kernel & Primitive Libraries ---
    Stage2bRepoSpec(
        name="ggml_cuda",
        domain="cuda",
        url="https://github.com/ggml-org/ggml.git",
        include_subdirs=("src/ggml-cuda",),
        extensions=(".cu", ".cuh", ".h", ".hpp"),
        min_bytes=512,
        priority=4,
    ),
    Stage2bRepoSpec(
        name="matx",
        domain="cuda",
        url="https://github.com/NVIDIA/MatX.git",
        include_subdirs=("include/matx",),
        extensions=(".cu", ".cuh", ".h", ".hpp"),
        min_bytes=512,
        priority=3,
    ),
    Stage2bRepoSpec(
        name="warp_cuda",
        domain="cuda",
        url="https://github.com/NVIDIA/warp.git",
        include_subdirs=("warp/native",),
        extensions=(".cu", ".cuh", ".h", ".hpp", ".cpp"),
        min_bytes=512,
        priority=3,
    ),
    Stage2bRepoSpec(
        name="cucollections",
        domain="cuda",
        url="https://github.com/NVIDIA/cuCollections.git",
        include_subdirs=("include/cuco",),
        extensions=(".cu", ".cuh", ".h", ".hpp"),
        min_bytes=512,
        priority=4,
    ),
    Stage2bRepoSpec(
        name="stdexec_nvexec",
        domain="cuda",
        url="https://github.com/NVIDIA/stdexec.git",
        include_subdirs=("include/nvexec",),
        extensions=(".cu", ".cuh", ".h", ".hpp"),
        min_bytes=512,
        priority=3,
    ),
    Stage2bRepoSpec(
        name="nvbench",
        domain="cuda",
        url="https://github.com/NVIDIA/nvbench.git",
        include_subdirs=("nvbench",),
        extensions=(".cu", ".cuh", ".h", ".hpp", ".cxx"),
        min_bytes=512,
        priority=3,
    ),
    Stage2bRepoSpec(
        name="nvshmem",
        domain="cuda",
        url="https://github.com/NVIDIA/nvshmem.git",
        include_subdirs=("src/device", "src/include"),
        extensions=(".cu", ".cuh", ".h", ".hpp", ".cpp"),
        min_bytes=512,
        priority=4,
    ),
    Stage2bRepoSpec(
        name="cuda_library_samples",
        domain="cuda",
        url="https://github.com/NVIDIA/CUDALibrarySamples.git",
        include_subdirs=("cuBLASLt", "cuBLAS", "cuSPARSE", "cuFFT", "cuSOLVER"),
        extensions=(".cu", ".cuh", ".h", ".hpp", ".cpp"),
        min_bytes=512,
        priority=3,
    ),
    Stage2bRepoSpec(
        name="fastertransformer",
        domain="cuda",
        url="https://github.com/NVIDIA/FasterTransformer.git",
        include_subdirs=("src/fastertransformer/kernels",),
        extensions=(".cu", ".cuh", ".h", ".hpp"),
        min_bytes=512,
        priority=4,
    ),
    Stage2bRepoSpec(
        name="tiny_cuda_nn",
        domain="cuda",
        url="https://github.com/NVlabs/tiny-cuda-nn.git",
        include_subdirs=("include/tiny-cuda-nn", "src"),
        extensions=(".cu", ".cuh", ".h", ".hpp"),
        min_bytes=512,
        priority=4,
    ),
    Stage2bRepoSpec(
        name="moderngpu",
        domain="cuda",
        url="https://github.com/moderngpu/moderngpu.git",
        include_subdirs=("src/moderngpu",),
        extensions=(".cu", ".cuh", ".h", ".hpp"),
        min_bytes=512,
        priority=4,
    ),
    Stage2bRepoSpec(
        name="bitsandbytes",
        domain="cuda",
        url="https://github.com/bitsandbytes-foundation/bitsandbytes.git",
        include_subdirs=("csrc",),
        extensions=(".cu", ".cuh", ".h", ".hpp", ".cpp"),
        min_bytes=512,
        priority=4,
    ),
    Stage2bRepoSpec(
        name="causal_conv1d",
        domain="cuda",
        url="https://github.com/Dao-AILab/causal-conv1d.git",
        include_subdirs=("csrc",),
        extensions=(".cu", ".cuh", ".h", ".hpp", ".cpp"),
        min_bytes=384,
        priority=5,
    ),
    Stage2bRepoSpec(
        name="mamba_cuda",
        domain="cuda",
        url="https://github.com/state-spaces/mamba.git",
        include_subdirs=("csrc/selective_scan",),
        extensions=(".cu", ".cuh", ".h", ".hpp", ".cpp"),
        min_bytes=384,
        priority=5,
    ),
    Stage2bRepoSpec(
        name="quack",
        domain="cuda",
        url="https://github.com/Dao-AILab/quack.git",
        include_subdirs=("quack",),
        extensions=(".py", ".cu", ".cuh", ".h", ".hpp"),
        min_bytes=384,
        priority=5,
    ),
    Stage2bRepoSpec(
        name="bytedance_flux",
        domain="cuda",
        url="https://github.com/bytedance/flux.git",
        include_subdirs=("src",),
        extensions=(".cu", ".cuh", ".h", ".hpp", ".cc"),
        min_bytes=512,
        priority=4,
    ),
    Stage2bRepoSpec(
        name="ginkgo_cuda",
        domain="cuda",
        url="https://github.com/ginkgo-project/ginkgo.git",
        include_subdirs=("cuda",),
        extensions=(".cu", ".cuh", ".h", ".hpp"),
        min_bytes=512,
        priority=3,
    ),
    Stage2bRepoSpec(
        name="arrayfire_cuda",
        domain="cuda",
        url="https://github.com/arrayfire/arrayfire.git",
        include_subdirs=("src/backend/cuda",),
        extensions=(".cu", ".cuh", ".h", ".hpp", ".cpp"),
        min_bytes=512,
        priority=3,
    ),
    Stage2bRepoSpec(
        name="opencv_cudev",
        domain="cuda",
        url="https://github.com/opencv/opencv_contrib.git",
        include_subdirs=("modules/cudev", "modules/cudaarithm"),
        extensions=(".cu", ".cuh", ".h", ".hpp"),
        min_bytes=512,
        priority=3,
    ),
    Stage2bRepoSpec(
        name="candle_cuda",
        domain="cuda",
        url="https://github.com/huggingface/candle.git",
        include_subdirs=("candle-kernels/src",),
        extensions=(".cu", ".cuh", ".h", ".hpp"),
        min_bytes=384,
        priority=4,
    ),
    Stage2bRepoSpec(
        name="cutlass_extra",
        domain="cuda",
        url="https://github.com/NVIDIA/cutlass.git",
        include_subdirs=("test/unit/cute", "test/unit/gemm", "media/docs/cpp/cute"),
        extensions=(".cu", ".cuh", ".h", ".hpp", ".md"),
        min_bytes=512,
        priority=4,
    ),
)

TT_REPOS_STAGE2B: tuple[Stage2bRepoSpec, ...] = (
    Stage2bRepoSpec(
        name="tt_llk",
        domain="tt",
        url="https://github.com/tenstorrent/tt-llk.git",
        include_subdirs=(),
        extensions=(".h", ".hpp", ".cpp", ".cc"),
        min_bytes=384,
        sparse_ext_only=True,
        priority=5,
    ),
    Stage2bRepoSpec(
        name="tt_mlir",
        domain="tt",
        url="https://github.com/tenstorrent/tt-mlir.git",
        include_subdirs=(
            "include/ttmlir/Dialect",
            "include/ttmlir/Target",
            "include/ttmlir/Transforms",
            "lib/Dialect",
            "lib/Conversion",
            "lib/Target",
            "lib/Transforms",
        ),
        extensions=(".cpp", ".h", ".hpp", ".td"),
        min_bytes=512,
        priority=4,
    ),
    Stage2bRepoSpec(
        name="tt_metal_extra",
        domain="tt",
        url="https://github.com/tenstorrent/tt-metal.git",
        include_subdirs=(
            "models",
            "tests/tt_metal/tt_metal/perf_microbenchmark",
            "tests/tt_metal/tt_metal/llk",
            "tests/tt_metal/tt_metal/dispatch",
            "tests/ttnn",
            "tt-train/sources/ttml",
            "tech_reports",
            "tt_metal/distributed",
            "tt_metal/fabric",
            "tt_metal/jit_build",
            "tt_metal/llrt",
            "tt_metal/common",
            "tt_metal/hostdevcommon",
            "tt_metal/test",
        ),
        extensions=(".cpp", ".hpp", ".h", ".cc", ".md"),
        min_bytes=512,
        priority=4,
    ),
)

ALL_NEW_REPO_SPECS_STAGE2B: tuple[Stage2bRepoSpec, ...] = (
    ZIG_REPOS_STAGE2B + CUDA_REPOS_STAGE2B + TT_REPOS_STAGE2B
)

# Existing cached repos in raw_repos/ scanned read-only for oversized (>180KB) chunking and replay.
EXISTING_REPOS_FOR_OVERSIZED: tuple[tuple[str, str, tuple[str, ...]], ...] = (
    ("zig", "zig", (".zig",)),
    ("roc", "zig", (".zig",)),
    ("bun", "zig", (".zig",)),
    ("ghostty", "zig", (".zig",)),
    ("tigerbeetle", "zig", (".zig",)),
    ("zml", "zig", (".zig",)),
    ("lightpanda", "zig", (".zig",)),
    ("dvui", "zig", (".zig",)),
    ("microzig", "zig", (".zig",)),
    ("flow", "zig", (".zig",)),
    ("mach", "zig", (".zig",)),
    ("zio", "zig", (".zig",)),
    ("cutlass", "cuda", (".cu", ".cuh", ".h", ".hpp")),
    ("flashinfer", "cuda", (".cu", ".cuh", ".h", ".hpp")),
    ("cccl", "cuda", (".cu", ".cuh", ".h", ".hpp")),
    ("tensorrt_llm", "cuda", (".cu", ".cuh", ".h", ".hpp")),
    ("pytorch_cuda", "cuda", (".cu", ".cuh", ".h", ".hpp")),
    ("vllm", "cuda", (".cu", ".cuh", ".h", ".hpp")),
    ("cuda_samples", "cuda", (".cu", ".cuh", ".h", ".hpp")),
    ("llama_cpp_cuda", "cuda", (".cu", ".cuh", ".h", ".hpp")),
    ("raft", "cuda", (".cu", ".cuh", ".h", ".hpp")),
    ("cudf", "cuda", (".cu", ".cuh", ".h", ".hpp")),
    ("xla_gpu", "cuda", (".cu", ".cuh", ".h", ".hpp")),
    ("tt_metal", "tt", (".cpp", ".hpp", ".h", ".cc")),
)

ZIG_REPLAY_PRIORITY_REPOS: tuple[str, ...] = (
    "zeller_local",
    "zig",
    "zig_langref",
    "tigerbeetle",
    "ghostty",
    "zml",
    "aro",
    "arocc",
    "zld",
    "zls",
    "libxev",
    "bun",
    "roc",
    "microzig",
    "zio",
    "flow",
    "dvui",
    "mach",
    "lightpanda",
)

TT_REPLAY_PRIORITY_REPOS: tuple[str, ...] = ("zeller_local", "tt_metal")

TRITON_REPLAY_REPOS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("fla", ("fla/ops",)),
    ("liger_kernel", ("src/liger_kernel/ops",)),
    ("triton_tutorials", ("python/tutorials", "python/triton_kernels", "python/examples")),
    ("flaggems", ("src/flag_gems/ops",)),
)

# ===========================================================================
# Stage-2b Fresh HuggingFace Sources (strictly SHA-deduped against EXP-0099)
# ===========================================================================

HF_STAGE2B_SPECS: tuple[Stage2bHfSpec, ...] = (
    # --- Math (~51M fresh: ALL remaining unused verified primer_v1 + ~30M fresh pretrain-math) ---
    Stage2bHfSpec(
        name="primer_v1_fresh",
        domain="math",
        repo_id="OSAILABS/model1-openai-math-primer-v1",
        filenames=(),
        list_prefix="data/train/",
        target_train_tokens=26_000_000,
        require_verified=True,
        prioritize_hard_tiers=True,
        exhaust_fresh=True,
    ),
    Stage2bHfSpec(
        name="nemotron_infinibyte_reasoning_s_fresh",
        domain="math",
        repo_id="OSAILABS/model1-pretrain-math",
        filenames=tuple(
            f"data/nemotron_infinibyte_reasoning/tier_s/shard_{i:05d}.parquet" for i in range(4, 16)
        ),
        target_train_tokens=11_000_000,
    ),
    Stage2bHfSpec(
        name="nemotron_math_textbooks_s_fresh",
        domain="math",
        repo_id="OSAILABS/model1-pretrain-math",
        filenames=tuple(
            f"data/nemotron_math_textbooks/tier_s/shard_{i:05d}.parquet" for i in range(4, 20)
        ),
        target_train_tokens=11_000_000,
    ),
    Stage2bHfSpec(
        name="nemotron_math_v2_s_fresh",
        domain="math",
        repo_id="OSAILABS/model1-pretrain-math",
        filenames=tuple(
            f"data/nemotron_math_v2/tier_s/shard_{i:05d}.parquet" for i in range(1, 8)
        ),
        target_train_tokens=4_500_000,
    ),
    Stage2bHfSpec(
        name="nemotron_infinibyte_reasoning_a_fresh",
        domain="math",
        repo_id="OSAILABS/model1-pretrain-math",
        filenames=tuple(
            f"data/nemotron_infinibyte_reasoning/tier_a/shard_{i:05d}.parquet" for i in range(1, 5)
        ),
        target_train_tokens=3_600_000,
    ),
    # --- Systems & Algorithmic Code (~28M fresh from model1-pretrain-code tier_s) ---
    Stage2bHfSpec(
        name="opc_algorithmic_s_fresh",
        domain="code_systems",
        repo_id="OSAILABS/model1-pretrain-code",
        filenames=tuple(
            f"data/opc_algorithmic/tier_s/shard_{i:05d}.parquet" for i in range(4, 16)
        ),
        target_train_tokens=8_000_000,
        filter_mode="code_systems",
    ),
    Stage2bHfSpec(
        name="nemotron_scientific_coding_s_fresh",
        domain="code_systems",
        repo_id="OSAILABS/model1-pretrain-code",
        filenames=tuple(
            f"data/nemotron_scientific_coding/tier_s/shard_{i:05d}.parquet" for i in range(4, 16)
        ),
        target_train_tokens=7_000_000,
        filter_mode="code_systems",
    ),
    Stage2bHfSpec(
        name="dolmino_stackexchange_s_fresh",
        domain="code_systems",
        repo_id="OSAILABS/model1-pretrain-code",
        filenames=tuple(
            f"data/dolmino_stackexchange/tier_s/shard_{i:05d}.parquet" for i in range(2, 7)
        ),
        target_train_tokens=3_000_000,
        filter_mode="code_systems",
    ),
    Stage2bHfSpec(
        name="opc_synth_snippets_s_systems",
        domain="code_systems",
        repo_id="OSAILABS/model1-pretrain-code",
        filenames=tuple(
            f"data/opc_synth_snippets/tier_s/shard_{i:05d}.parquet" for i in range(0, 8)
        ),
        target_train_tokens=5_500_000,
        filter_mode="code_systems",
    ),
    Stage2bHfSpec(
        name="opc_synth_qa_s_systems",
        domain="code_systems",
        repo_id="OSAILABS/model1-pretrain-code",
        filenames=tuple(
            f"data/opc_synth_qa/tier_s/shard_{i:05d}.parquet" for i in range(0, 8)
        ),
        target_train_tokens=4_500_000,
        filter_mode="code_systems",
    ),
    # --- STEM / CS / Systems Science (~17M fresh from model1-pretrain-science tier_s) ---
    Stage2bHfSpec(
        name="nemotron_stem_sft_p01_s",
        domain="science",
        repo_id="OSAILABS/model1-pretrain-science",
        filenames=tuple(
            f"data/nemotron_stem_sft_p01/tier_s/shard_{i:05d}.parquet" for i in range(0, 6)
        ),
        target_train_tokens=7_000_000,
        filter_mode="science_stem",
    ),
    Stage2bHfSpec(
        name="nemotron_stem_sft_p02_s",
        domain="science",
        repo_id="OSAILABS/model1-pretrain-science",
        filenames=tuple(
            f"data/nemotron_stem_sft_p02/tier_s/shard_{i:05d}.parquet" for i in range(0, 6)
        ),
        target_train_tokens=6_000_000,
        filter_mode="science_stem",
    ),
    Stage2bHfSpec(
        name="nemotron_science_v1_s",
        domain="science",
        repo_id="OSAILABS/model1-pretrain-science",
        filenames=tuple(
            f"data/nemotron_science_v1/tier_s/shard_{i:05d}.parquet" for i in range(0, 5)
        ),
        target_train_tokens=2_500_000,
        filter_mode="science_stem",
    ),
    Stage2bHfSpec(
        name="nemotron_rqa_p01_s",
        domain="science",
        repo_id="OSAILABS/model1-pretrain-science",
        filenames=tuple(
            f"data/nemotron_rqa_p01/tier_s/shard_{i:05d}.parquet" for i in range(0, 4)
        ),
        target_train_tokens=1_500_000,
        filter_mode="science_stem",
    ),
    # --- Fresh Web tier_s replay (~6M fresh + ~3M Wave-2 bin replay = ~9M web_replay) ---
    Stage2bHfSpec(
        name="fineweb_edu_100bt_p02_s_fresh",
        domain="web_replay",
        repo_id="OSAILABS/model1-pretrain-web",
        filenames=("data/fineweb_edu_100bt_p02/tier_s/shard_00000.parquet",),
        target_train_tokens=2_000_000,
    ),
    Stage2bHfSpec(
        name="fineweb_edu_100bt_p03_s_fresh",
        domain="web_replay",
        repo_id="OSAILABS/model1-pretrain-web",
        filenames=("data/fineweb_edu_100bt_p03/tier_s/shard_00000.parquet",),
        target_train_tokens=1_500_000,
    ),
    Stage2bHfSpec(
        name="nemotron_wiki_rewrite_s_fresh",
        domain="web_replay",
        repo_id="OSAILABS/model1-pretrain-web",
        filenames=("data/nemotron_wiki_rewrite/tier_s/shard_00001.parquet",),
        target_train_tokens=1_500_000,
    ),
    Stage2bHfSpec(
        name="smollm_cosmopedia_v2_p01_s_fresh",
        domain="web_replay",
        repo_id="OSAILABS/model1-pretrain-web",
        filenames=("data/smollm_cosmopedia_v2_p01/tier_s/shard_00000.parquet",),
        target_train_tokens=1_000_000,
    ),
)


# ===========================================================================
# EXP-0099 Seen-Document Freshness Index
# ===========================================================================

def load_seen_exp99_index(
    exp99_dir: Path,
    tokenizer: Any,
    eos_id: int,
    *,
    batch_size: int = 512,
) -> Exp99SeenIndex:
    """Decode all EOS-delimited docs in EXP-0099 train shards into a freshness hash index."""
    import numpy as np

    manifest_path = exp99_dir / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"EXP-0099 manifest not found: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    train_shards: list[str] = manifest.get("train_shards", [])
    if not train_shards:
        raise ValueError(f"No train_shards in EXP-0099 manifest: {manifest_path}")

    t0 = time.monotonic()
    exact_shas: set[str] = set()
    line_stripped_shas: set[str] = set()
    token_shas: set[str] = set()
    docs_indexed = 0
    carry: Any = np.empty(0, dtype="<u4")
    batch_ids: list[list[int]] = []

    def _flush() -> None:
        nonlocal docs_indexed
        if not batch_ids:
            return
        texts = tokenizer.decode_batch(batch_ids, skip_special_tokens=True)
        for txt in texts:
            docs_indexed += 1
            _, body = bsc.strip_code_header(txt)
            for cand in (txt, body):
                if not cand:
                    continue
                exact_shas.add(bsc.sha256_text(cand.rstrip()))
                exact_shas.add(bsc.sha256_text(cand.strip()))
                ls = bsc.normalize_line_stripped(cand)
                if ls:
                    line_stripped_shas.add(bsc.sha256_text(ls))
        batch_ids.clear()

    for rel in train_shards:
        arr = np.fromfile(exp99_dir / rel, dtype="<u4")
        if len(carry) > 0:
            arr = np.concatenate([carry, arr])
        eos_pos = np.where(arr == eos_id)[0]
        start = 0
        for pos in eos_pos:
            end = int(pos)
            if end > start:
                doc_arr = arr[start:end]
                doc_with_eos = arr[start : end + 1]
                token_shas.add(hashlib.sha256(doc_with_eos.tobytes()).hexdigest())
                batch_ids.append(doc_arr.tolist())
                if len(batch_ids) >= batch_size:
                    _flush()
            start = end + 1
        carry = arr[start:].copy() if start < len(arr) else np.empty(0, dtype="<u4")

    if len(carry) > 0:
        batch_ids.append(carry.tolist())
    _flush()

    idx = Exp99SeenIndex(
        source_dir=exp99_dir,
        docs_indexed=docs_indexed,
        exact_shas=exact_shas,
        line_stripped_shas=line_stripped_shas,
        token_shas=token_shas,
    )
    LOGGER.info("Loaded EXP-0099 seen index in %.1fs: %s", time.monotonic() - t0, idx.stats())
    return idx


# ===========================================================================
# Filtering & Chunking Helpers
# ===========================================================================

def is_skipped_stage2b_path(
    rel_path: str,
    *,
    skip_subpaths: tuple[str, ...] = (),
    skip_path_substrings: tuple[str, ...] = (),
    allow_third_party: bool = False,
) -> bool:
    norm = rel_path.replace("\\", "/").lower().strip("/")
    for sub in skip_subpaths:
        s = sub.replace("\\", "/").lower().strip("/")
        if norm == s or norm.startswith(s + "/") or f"/{s}/" in norm:
            return True
    if any(tok.lower() in norm for tok in skip_path_substrings):
        return True
    if any(tok in norm for tok in _EXTRA_SKIP_PATH_SUBSTRINGS):
        return True
    parts = norm.split("/")
    skip_parts = bsc.SKIP_PATH_PARTS - ({"third_party"} if allow_third_party else set())
    if any(p in skip_parts for p in parts[:-1]):
        return True
    fname = parts[-1]
    return fname.endswith(bsc.SKIP_FILE_SUFFIXES) or fname.endswith(_EXTRA_SKIP_FILE_SUFFIXES)


def chunk_oversized_code(
    text: str,
    *,
    target_bytes: int = DEFAULT_CHUNK_TARGET_BYTES,
    max_chunk_bytes: int = DEFAULT_CHUNK_MAX_BYTES,
    min_chunk_bytes: int = DEFAULT_CHUNK_MIN_BYTES,
) -> list[str]:
    """Split a large clean compiler/kernel source file cleanly at declaration boundaries."""
    lines = text.splitlines()
    if not lines:
        return []
    chunks: list[str] = []
    cur: list[str] = []
    cur_bytes = 0
    prev_blank = True

    for line in lines:
        lb = len(line.encode("utf-8")) + 1
        is_decl = prev_blank and bool(_CHUNK_BOUNDARY_RE.match(line))
        should_split = (
            cur
            and (
                (cur_bytes >= target_bytes and is_decl)
                or (cur_bytes + lb > max_chunk_bytes)
            )
        )
        if should_split:
            piece = "\n".join(cur).rstrip()
            if len(piece.encode("utf-8")) >= min_chunk_bytes:
                chunks.append(piece)
            cur = [line]
            cur_bytes = lb
        else:
            cur.append(line)
            cur_bytes += lb
        prev_blank = not line.strip()

    if cur:
        piece = "\n".join(cur).rstrip()
        if len(piece.encode("utf-8")) >= min_chunk_bytes:
            chunks.append(piece)
    return chunks


def _emit_clean_code_docs(
    raw_bytes_data: bytes,
    *,
    domain: str,
    source_name: str,
    rel_path: str,
    min_bytes: int,
    max_bytes: int,
    single_doc_max_bytes: int,
    allow_val: bool,
    priority: int,
    audit: Stage2bAudit,
    blocklist: bsc.FrozenValBlocklist | None,
    oversized_only: bool = False,
) -> list[bsc.RawDoc]:
    n_bytes = len(raw_bytes_data)
    if oversized_only:
        if n_bytes <= single_doc_max_bytes or n_bytes > max_bytes:
            return []
    else:
        if n_bytes < min_bytes:
            audit.skipped_undersized += 1
            return []
        if n_bytes > max_bytes:
            audit.skipped_oversized += 1
            return []
    if b"\x00" in raw_bytes_data:
        audit.skipped_non_utf8 += 1
        return []
    try:
        text = raw_bytes_data.decode("utf-8")
    except UnicodeDecodeError:
        audit.skipped_non_utf8 += 1
        return []
    if not text.strip():
        audit.skipped_empty += 1
        return []
    if bsc.has_generated_banner(text):
        audit.skipped_generated_or_fixture += 1
        return []
    if bsc.is_giant_table_or_blob(text, is_code=True):
        audit.skipped_giant_table += 1
        return []
    if contains_sealed_marker_stage2b(rel_path, text) is not None:
        audit.sealed_hits_removed += 1
        return []

    # Check the whole file path and full content against the frozen val blocklist first so
    # even chunks of a val file can NEVER leak into train.
    if blocklist is not None:
        norm_rel = rel_path.replace("\\", "/").lower().strip("/")
        src_low = source_name.lower()
        if (
            f"{src_low}/{norm_rel}" in blocklist.code_path_keys
            or f"{domain.lower()}/{src_low}/{norm_rel}" in blocklist.code_path_keys
            or blocklist.match_reason(
                text.rstrip(),
                domain=domain,
                source=source_name,
                rel_path=rel_path,
                sha256=bsc.sha256_text(text.rstrip()),
            )
            is not None
        ):
            audit.frozen_val_filtered += 1
            return []

    out: list[bsc.RawDoc] = []
    if n_bytes <= single_doc_max_bytes:
        canonical = text.rstrip()
        sha = bsc.sha256_text(canonical)
        out.append(
            bsc.RawDoc(
                domain=domain,
                source=source_name,
                rel_path=rel_path,
                text=canonical,
                sha256=sha,
                is_code=True,
                allow_val=allow_val,
                priority=priority,
                sub_source=source_name,
                raw_bytes=n_bytes,
            )
        )
        return out

    # Chunk oversized clean source file at declaration boundaries.
    pieces = chunk_oversized_code(text)
    if not pieces:
        return []
    audit.chunked_files += 1
    for ci, piece in enumerate(pieces):
        chunk_rel = f"{rel_path}::chunk_{ci:02d}"
        if contains_sealed_marker_stage2b(chunk_rel, piece) is not None:
            audit.sealed_hits_removed += 1
            continue
        sha = bsc.sha256_text(piece)
        if blocklist is not None and blocklist.match_reason(
            piece, domain=domain, source=source_name, rel_path=chunk_rel, sha256=sha
        ):
            audit.frozen_val_filtered += 1
            continue
        audit.chunked_docs_emitted += 1
        out.append(
            bsc.RawDoc(
                domain=domain,
                source=source_name,
                rel_path=chunk_rel,
                text=piece,
                sha256=sha,
                is_code=True,
                allow_val=allow_val,
                priority=priority,
                sub_source=f"{source_name}_chunked",
                raw_bytes=len(piece.encode("utf-8")),
            )
        )
    return out


def collect_stage2b_code_dir(
    root: Path,
    *,
    domain: str,
    source_name: str,
    extensions: tuple[str, ...],
    min_bytes: int = 384,
    max_bytes: int = DEFAULT_STAGE2B_MAX_FILE_BYTES,
    single_doc_max_bytes: int = DEFAULT_STAGE2B_SINGLE_DOC_MAX_BYTES,
    include_subdirs: tuple[str, ...] = (),
    skip_subpaths: tuple[str, ...] = (),
    skip_path_substrings: tuple[str, ...] = (),
    allow_third_party: bool = False,
    allow_val: bool = True,
    priority: int = 2,
    oversized_only: bool = False,
    audit: Stage2bAudit,
    blocklist: bsc.FrozenValBlocklist | None = None,
) -> list[bsc.RawDoc]:
    ext_set = {e.lower() for e in extensions}
    if include_subdirs:
        scan_roots = [root / s for s in include_subdirs if (root / s).is_dir()]
        if not scan_roots:
            return []
    else:
        scan_roots = [root]

    docs: list[bsc.RawDoc] = []
    seen_paths: set[Path] = set()
    for sroot in scan_roots:
        for path in sorted(sroot.rglob("*")):
            if not path.is_file() or path in seen_paths:
                continue
            if path.suffix.lower() not in ext_set:
                continue
            seen_paths.add(path)
            rel_path = path.relative_to(root).as_posix()
            if is_skipped_stage2b_path(
                rel_path,
                skip_subpaths=skip_subpaths,
                skip_path_substrings=skip_path_substrings,
                allow_third_party=allow_third_party,
            ):
                audit.skipped_generated_or_fixture += 1
                continue
            try:
                raw_data = path.read_bytes()
            except OSError:
                continue
            docs.extend(
                _emit_clean_code_docs(
                    raw_data,
                    domain=domain,
                    source_name=source_name,
                    rel_path=rel_path,
                    min_bytes=min_bytes,
                    max_bytes=max_bytes,
                    single_doc_max_bytes=single_doc_max_bytes,
                    allow_val=allow_val,
                    priority=priority,
                    audit=audit,
                    blocklist=blocklist,
                    oversized_only=oversized_only,
                )
            )
    return docs


def collect_new_repos_stage2b(
    raw_repos_stage2b_dir: Path,
    *,
    clone_workers: int,
    skip_clone: bool,
    force_clone: bool,
    audit: Stage2bAudit,
    blocklist: bsc.FrozenValBlocklist | None,
) -> dict[str, list[bsc.RawDoc]]:
    """Clone (into raw_repos_stage2b/) and collect all new Zig/CUDA/TT repos."""
    by_domain: dict[str, list[bsc.RawDoc]] = {"zig": [], "cuda": [], "tt": []}
    repo_paths: dict[str, Path | None] = {}

    if skip_clone:
        for spec in ALL_NEW_REPO_SPECS_STAGE2B:
            cand = raw_repos_stage2b_dir / spec.name
            repo_paths[spec.name] = cand if (cand / ".git").exists() else None
    else:
        n_workers = max(1, min(clone_workers, len(ALL_NEW_REPO_SPECS_STAGE2B)))
        LOGGER.info(
            "Cloning/reusing %d Stage-2b repos into %s (workers=%d)...",
            len(ALL_NEW_REPO_SPECS_STAGE2B),
            raw_repos_stage2b_dir,
            n_workers,
        )
        with ThreadPoolExecutor(max_workers=n_workers) as pool:
            futs = {
                pool.submit(
                    bsc.ensure_repo_cloned,
                    spec.to_base_spec(),
                    raw_repos_stage2b_dir,
                    force_clone,
                ): spec.name
                for spec in ALL_NEW_REPO_SPECS_STAGE2B
            }
            for fut in as_completed(futs):
                rname = futs[fut]
                try:
                    repo_paths[rname] = fut.result()
                except Exception as exc:
                    LOGGER.warning("[%s] clone worker error: %s", rname, exc)
                    repo_paths[rname] = None

    for spec in ALL_NEW_REPO_SPECS_STAGE2B:
        repo_path = repo_paths.get(spec.name)
        if repo_path is None:
            audit.repo_status[f"{spec.domain}:{spec.name}"] = {
                "status": "skipped_or_failed",
                "files": 0,
                "raw_bytes": 0,
            }
            continue
        scan_subdirs = () if spec.sparse_ext_only else spec.include_subdirs
        docs = collect_stage2b_code_dir(
            repo_path,
            domain=spec.domain,
            source_name=spec.name,
            extensions=spec.extensions,
            min_bytes=spec.min_bytes,
            max_bytes=spec.max_bytes,
            include_subdirs=scan_subdirs,
            skip_subpaths=spec.skip_subpaths,
            skip_path_substrings=spec.skip_path_substrings,
            allow_third_party=spec.allow_third_party,
            allow_val=True,
            priority=spec.priority,
            audit=audit,
            blocklist=blocklist,
        )
        by_domain[spec.domain].extend(docs)
        raw_b = sum(d.raw_bytes for d in docs)
        audit.repo_status[f"{spec.domain}:{spec.name}"] = {
            "status": "ok",
            "files": len(docs),
            "raw_bytes": raw_b,
        }
        if docs:
            LOGGER.info("[%s/%s] collected %d docs (%.2f MB)", spec.domain, spec.name, len(docs), raw_b / 1e6)
    return by_domain


def collect_existing_repos_and_local(
    raw_repos_dir: Path,
    zeller_dir: Path,
    *,
    audit: Stage2bAudit,
    blocklist: bsc.FrozenValBlocklist | None,
) -> tuple[dict[str, list[bsc.RawDoc]], dict[str, list[bsc.RawDoc]], list[bsc.RawDoc]]:
    """Read-only harvest from raw_repos/ and zeller/ into (fresh_chunks, replay_pool, triton_pool)."""
    oversized_chunks: dict[str, list[bsc.RawDoc]] = {"zig": [], "cuda": [], "tt": []}
    replay_pool: dict[str, list[bsc.RawDoc]] = {"zig": [], "cuda": [], "tt": []}
    triton_pool: list[bsc.RawDoc] = []

    # 1. Local Zeller files (high priority anchor in replay pool).
    local_specs = [
        ("zig", "zeller_local", zeller_dir / "src", (".zig",)),
        ("cuda", "zeller_local", zeller_dir / "kernels" / "cuda", (".cu", ".cuh", ".h", ".hpp")),
        ("tt", "zeller_local", zeller_dir / "kernels" / "tt", (".cpp", ".hpp", ".h", ".cc")),
    ]
    for dom, sname, lpath, exts in local_specs:
        if not lpath.is_dir():
            continue
        docs = collect_stage2b_code_dir(
            lpath,
            domain=dom,
            source_name=sname,
            extensions=exts,
            min_bytes=256,
            allow_val=False,
            priority=100,
            audit=audit,
            blocklist=blocklist,
        )
        replay_pool[dom].extend(docs)
        audit.repo_status[f"{dom}:{sname}"] = {
            "status": "ok",
            "files": len(docs),
            "raw_bytes": sum(d.raw_bytes for d in docs),
        }

    # 2. Clean oversized (180KB..2MB) files from existing raw_repos/ (skipped by EXP-0099).
    for rname, dom, exts in EXISTING_REPOS_FOR_OVERSIZED:
        rpath = raw_repos_dir / rname
        if not rpath.is_dir():
            continue
        docs = collect_stage2b_code_dir(
            rpath,
            domain=dom,
            source_name=rname,
            extensions=exts,
            oversized_only=True,
            max_bytes=DEFAULT_STAGE2B_MAX_FILE_BYTES,
            priority=5,
            audit=audit,
            blocklist=blocklist,
        )
        if docs:
            oversized_chunks[dom].extend(docs)
            raw_b = sum(d.raw_bytes for d in docs)
            audit.repo_status[f"{dom}:{rname}_oversized_chunks"] = {
                "status": "ok",
                "files": len(docs),
                "raw_bytes": raw_b,
            }
            LOGGER.info("[%s/%s_chunks] emitted %d chunks (%.2f MB)", dom, rname, len(docs), raw_b / 1e6)

    # 3. Curated replay pools for Zig & TT (and any unconsumed regular files in existing raw_repos/).
    for rname in ZIG_REPLAY_PRIORITY_REPOS:
        if rname == "zeller_local":
            continue
        rpath = raw_repos_dir / ("zig" if rname == "zig_langref" else rname)
        if not rpath.is_dir():
            continue
        if rname == "zig_langref":
            # Use a compatible base AuditCounters shim for helper reuse.
            tmp_audit = bsc.AuditCounters()
            ldocs = bsc.extract_zig_langref_docs(
                rpath, max_bytes=DEFAULT_STAGE2B_SINGLE_DOC_MAX_BYTES, audit=tmp_audit, blocklist=blocklist
            )
            audit.sealed_hits_removed += tmp_audit.sealed_hits_removed
            audit.frozen_val_filtered += tmp_audit.frozen_val_filtered
            clean_ldocs = []
            for d in ldocs:
                if contains_sealed_marker_stage2b(d.rel_path, d.text) is not None:
                    audit.sealed_hits_removed += 1
                    continue
                d.priority = 60
                clean_ldocs.append(d)
            replay_pool["zig"].extend(clean_ldocs)
            continue
        prio = 80 if rname == "zig" else (55 if rname in {"tigerbeetle", "ghostty", "zml", "aro", "zld", "zls"} else 20)
        docs = collect_stage2b_code_dir(
            rpath,
            domain="zig",
            source_name=rname,
            extensions=(".zig",),
            min_bytes=384,
            max_bytes=DEFAULT_STAGE2B_SINGLE_DOC_MAX_BYTES,
            priority=prio,
            audit=audit,
            blocklist=blocklist,
        )
        replay_pool["zig"].extend(docs)

    tt_root = raw_repos_dir / "tt_metal"
    if tt_root.is_dir():
        tt_docs = collect_stage2b_code_dir(
            tt_root,
            domain="tt",
            source_name="tt_metal",
            extensions=(".cpp", ".hpp", ".h", ".cc"),
            min_bytes=512,
            max_bytes=DEFAULT_STAGE2B_SINGLE_DOC_MAX_BYTES,
            include_subdirs=(
                "tt_metal/programming_examples",
                "tt_metal/hw",
                "tt_metal/impl",
                "tt_metal/api",
                "ttnn/cpp/ttnn/operations",
            ),
            priority=40,
            audit=audit,
            blocklist=blocklist,
        )
        replay_pool["tt"].extend(tt_docs)

    # 4. Triton OSS replay pool from raw_repos/.
    for rname, subdirs in TRITON_REPLAY_REPOS:
        rpath = raw_repos_dir / rname
        if not rpath.is_dir():
            continue
        docs = collect_stage2b_code_dir(
            rpath,
            domain="triton_replay",
            source_name=rname,
            extensions=(".py",),
            min_bytes=384,
            max_bytes=DEFAULT_STAGE2B_SINGLE_DOC_MAX_BYTES,
            include_subdirs=subdirs,
            priority=20,
            audit=audit,
            blocklist=blocklist,
        )
        triton_pool.extend(docs)

    return oversized_chunks, replay_pool, triton_pool


# ===========================================================================
# Stage-2b HuggingFace Collection (fresh-first, quality-scored)
# ===========================================================================

def _score_code_systems_doc(text: str, regime: str, data_value: float) -> int:
    strong_hits = len(_SYSTEMS_CODE_STRONG_RE.findall(text))
    has_lang = bool(_SYSTEMS_CODE_LANG_RE.search(text))
    score = 0
    if regime == "Goldilocks":
        score += 2
    if data_value >= 1.8:
        score += 1
    if has_lang:
        score += 2
    score += min(strong_hits, 4)
    return score


def _score_science_stem_doc(text: str, regime: str, data_value: float) -> int:
    """Return <0 to drop noisy OCR/medical docs, otherwise priority score."""
    if _OCR_NOISE_RE.search(text):
        return -1
    rej_hits = len(_SCIENCE_REJECT_RE.findall(text))
    keep_hits = len(_SCIENCE_KEEP_RE.findall(text))
    if rej_hits >= 2 and keep_hits < 2:
        return -1
    if keep_hits == 0 and rej_hits >= 1:
        return -1
    score = min(keep_hits, 6)
    if regime == "Goldilocks":
        score += 2
    if data_value >= 1.8:
        score += 1
    return score


def collect_hf_stage2b(
    specs: tuple[Stage2bHfSpec, ...],
    raw_hf_dir: Path,
    *,
    seed: int,
    hf_workers: int,
    sample_factor: float,
    max_bytes: int,
    seen_exp99: Exp99SeenIndex,
    blocklist: bsc.FrozenValBlocklist | None,
    audit: Stage2bAudit,
) -> dict[str, list[bsc.RawDoc]]:
    """Download/cache fresh OSAILABS parquet shards and extract EXP-0099-disjoint docs."""
    import pyarrow.parquet as pq

    base_specs = tuple(
        bsc.HfSourceSpec(
            name=s.name,
            repo_id=s.repo_id,
            filenames=s.filenames,
            target_train_tokens=s.target_train_tokens,
            target_val_tokens=0,
            require_verified=s.require_verified,
            prioritize_hard_tiers=s.prioritize_hard_tiers,
            list_prefix=s.list_prefix,
        )
        for s in specs
    )
    paths_by_spec = bsc._download_hf_shards_parallel(base_specs, raw_hf_dir, max_workers=hf_workers)
    rng = random.Random(seed + 577)
    out: dict[str, list[bsc.RawDoc]] = defaultdict(list)

    for spec in specs:
        local_paths = paths_by_spec.get(spec.name, [])
        if not local_paths:
            LOGGER.warning("[%s/%s] no parquet shards available", spec.domain, spec.name)
            continue
        # Oversample slightly for filtered corpora so we hit target even after quality filtering.
        eff_factor = sample_factor * (1.8 if spec.filter_mode != "none" else 1.25)
        sample_budget_toks = int(spec.target_train_tokens * eff_factor)
        per_shard_budget = max(sample_budget_toks // max(len(local_paths), 1), 300_000)

        spec_docs: list[bsc.RawDoc] = []
        skipped_exp99 = 0
        skipped_quality = 0
        for lp in local_paths:
            pf = pq.ParquetFile(lp)
            col_names = pf.schema_arrow.names
            text_col = bsc._extract_text_col(col_names)
            read_cols = [text_col]
            for opt in (
                "doc_id",
                "verified",
                "difficulty_tier",
                "is_landmark",
                "tok_len",
                "n_chars",
                "regime",
                "data_value",
            ):
                if opt in col_names:
                    read_cols.append(opt)

            est_toks = 0
            rg_indices = list(range(pf.num_row_groups))
            rng.shuffle(rg_indices)
            for rg_idx in rg_indices:
                if not spec.exhaust_fresh and est_toks >= per_shard_budget:
                    break
                tbl = pf.read_row_group(rg_idx, columns=read_cols)
                n_rows = tbl.num_rows
                row_order = list(range(n_rows))
                rng.shuffle(row_order)
                cols_py = {c: tbl.column(c).to_pylist() for c in read_cols}
                for i in row_order:
                    if not spec.exhaust_fresh and est_toks >= per_shard_budget:
                        break
                    if spec.require_verified and "verified" in cols_py and not cols_py["verified"][i]:
                        continue
                    text = cols_py[text_col][i]
                    if not isinstance(text, str):
                        audit.skipped_empty += 1
                        continue
                    canonical = text.strip()
                    if not canonical:
                        audit.skipped_empty += 1
                        continue
                    raw_b = len(canonical.encode("utf-8"))
                    if raw_b < 128:
                        audit.skipped_undersized += 1
                        continue
                    if raw_b > max_bytes:
                        audit.skipped_oversized += 1
                        continue
                    doc_id = str(cols_py["doc_id"][i]) if "doc_id" in cols_py else f"{lp.stem}:{rg_idx}:{i}"
                    if contains_sealed_marker_stage2b(doc_id, canonical) is not None:
                        audit.sealed_hits_removed += 1
                        continue
                    sha = bsc.sha256_text(canonical)
                    if seen_exp99.is_seen(canonical, sha256=sha):
                        skipped_exp99 += 1
                        audit.exp99_seen_filtered_for_fresh += 1
                        continue
                    if blocklist is not None and blocklist.match_reason(
                        canonical,
                        domain=spec.domain,
                        source=spec.repo_id,
                        rel_path=f"{spec.name}/{doc_id}",
                        sha256=sha,
                    ):
                        audit.frozen_val_filtered += 1
                        continue

                    regime = str(cols_py["regime"][i]) if "regime" in cols_py and cols_py["regime"][i] else ""
                    dv_raw = cols_py["data_value"][i] if "data_value" in cols_py else None
                    data_val = float(dv_raw) if dv_raw is not None else 0.0
                    prio = 1
                    if spec.prioritize_hard_tiers:
                        tier = str(cols_py["difficulty_tier"][i] or "") if "difficulty_tier" in cols_py else ""
                        is_lm = bool(cols_py["is_landmark"][i]) if "is_landmark" in cols_py else False
                        if is_lm or tier in {"T1", "T2"}:
                            prio = 3
                    if spec.filter_mode == "code_systems":
                        score = _score_code_systems_doc(canonical, regime, data_val)
                        # Drop docs with zero systems/code signal (e.g. stray bios in web-code scrapes).
                        if score < 2:
                            skipped_quality += 1
                            audit.skipped_domain_quality += 1
                            continue
                        prio = score
                    elif spec.filter_mode == "science_stem":
                        score = _score_science_stem_doc(canonical, regime, data_val)
                        if score < 1:
                            skipped_quality += 1
                            audit.skipped_domain_quality += 1
                            continue
                        prio = score

                    tok_est = int(cols_py["tok_len"][i]) if ("tok_len" in cols_py and cols_py["tok_len"][i]) else 0
                    if tok_est <= 0:
                        tok_est = max(1, raw_b // 3)
                    est_toks += tok_est
                    spec_docs.append(
                        bsc.RawDoc(
                            domain=spec.domain,
                            source=spec.repo_id,
                            rel_path=f"{spec.name}/{doc_id}",
                            text=canonical,
                            sha256=sha,
                            is_code=False,
                            allow_val=True,
                            priority=prio,
                            sub_source=spec.name,
                            raw_bytes=raw_b,
                        )
                    )

        raw_mb = sum(d.raw_bytes for d in spec_docs) / 1e6
        audit.hf_source_stats[spec.name] = {
            "domain": spec.domain,
            "repo_id": spec.repo_id,
            "shards": len(local_paths),
            "fresh_sampled_docs": len(spec_docs),
            "fresh_sampled_bytes": sum(d.raw_bytes for d in spec_docs),
            "skipped_exp99_seen": skipped_exp99,
            "skipped_quality": skipped_quality,
            "target_train_tokens": spec.target_train_tokens,
        }
        LOGGER.info(
            "[%s/%s] %d fresh docs (%.2f MB) from %d shards (skipped_exp99=%d skipped_qual=%d)",
            spec.domain,
            spec.name,
            len(spec_docs),
            raw_mb,
            len(local_paths),
            skipped_exp99,
            skipped_quality,
        )
        out[spec.domain].extend(spec_docs)
    return out


# ===========================================================================
# Triton Seed JSONL + Optional Verified Synth-CPT JSONL Slot
# ===========================================================================

def _extract_synth_text(row: dict[str, Any]) -> str:
    segs = row.get("segments")
    if isinstance(segs, list):
        joined = bsc._join_segments(segs)
        if joined:
            return joined
    if isinstance(row.get("text"), str) and row["text"].strip():
        return row["text"].strip()
    if isinstance(row.get("messages"), list):
        parts: list[str] = []
        for msg in row["messages"]:
            if isinstance(msg, dict) and isinstance(msg.get("content"), str):
                role = str(msg.get("role", "user")).strip().upper()
                parts.append(f"### {role}\n{msg['content'].strip()}")
        if parts:
            return "\n\n".join(parts)
    for pk, rk in (("prompt", "response"), ("spec", "code"), ("instruction", "output")):
        pv = row.get(pk)
        rv = row.get(rk)
        if isinstance(pv, str) and isinstance(rv, str) and pv.strip() and rv.strip():
            return f"{pv.strip()}\n\n{rv.strip()}"
    return ""


def collect_synth_jsonl(
    synth_path: Path,
    *,
    max_bytes: int,
    blocklist: bsc.FrozenValBlocklist | None,
    audit: Stage2bAudit,
) -> list[bsc.RawDoc]:
    """Load optional verified synthetic CPT/repair JSONL with strict sealed/val firewall."""
    docs: list[bsc.RawDoc] = []
    if not synth_path.is_file():
        raise FileNotFoundError(f"--synth-jsonl not found: {synth_path}")
    with synth_path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            meta = " ".join(str(row.get(k, "")) for k in ("kind", "task_id", "skill", "lang", "source"))
            body = _extract_synth_text(row)
            if not body:
                audit.skipped_empty += 1
                continue
            if contains_sealed_marker_stage2b(meta, body) is not None:
                audit.synth_sealed_removed += 1
                audit.sealed_hits_removed += 1
                continue
            raw_b = len(body.encode("utf-8"))
            if raw_b < 64:
                audit.skipped_undersized += 1
                continue
            if raw_b > max_bytes:
                audit.skipped_oversized += 1
                continue
            rel = str(row.get("task_id") or row.get("id") or f"{synth_path.name}:{line_no}")
            sha = bsc.sha256_text(body)
            if blocklist is not None and blocklist.match_reason(
                body, domain="synth_cpt", source=synth_path.stem, rel_path=rel, sha256=sha
            ):
                audit.synth_val_filtered += 1
                audit.frozen_val_filtered += 1
                continue
            docs.append(
                bsc.RawDoc(
                    domain="synth_cpt",
                    source=synth_path.stem,
                    rel_path=rel,
                    text=body,
                    sha256=sha,
                    is_code=False,
                    allow_val=False,
                    priority=120,
                    sub_source=str(row.get("kind") or synth_path.stem),
                    raw_bytes=raw_b,
                )
            )
    audit.synth_docs_loaded = len(docs)
    LOGGER.info(
        "[synth_cpt] loaded %d clean docs (%.2f MB) from %s (sealed_rm=%d val_rm=%d)",
        len(docs),
        sum(d.raw_bytes for d in docs) / 1e6,
        synth_path,
        audit.synth_sealed_removed,
        audit.synth_val_filtered,
    )
    return docs


def collect_triton_seed_stage2b(
    seed_dir: Path,
    *,
    max_bytes: int,
    blocklist: bsc.FrozenValBlocklist | None,
    audit: Stage2bAudit,
) -> list[bsc.RawDoc]:
    tmp_audit = bsc.AuditCounters()
    docs = bsc.collect_triton_seed_domain(
        seed_dir=seed_dir,
        audit=tmp_audit,
        max_bytes=max_bytes,
        blocklist=blocklist,
        pin_seed=True,
    )
    audit.sealed_hits_removed += tmp_audit.sealed_hits_removed
    audit.frozen_val_filtered += tmp_audit.frozen_val_filtered
    clean: list[bsc.RawDoc] = []
    for d in docs:
        if contains_sealed_marker_stage2b(d.rel_path, d.text) is not None:
            audit.sealed_hits_removed += 1
            continue
        d.domain = "triton_replay"
        d.priority = 90
        clean.append(d)
    return clean


# ===========================================================================
# Fresh-First Packing Helpers
# ===========================================================================

def _encode_up_to_target(
    raw_docs: list[bsc.RawDoc],
    target_tokens: int,
    domain: str,
    tokenizer: Any,
    eos_id: int,
    vocab_size: int,
    *,
    batch_limit: int = 1024,
) -> tuple[list[bsc.TokenizedDoc], int]:
    out: list[bsc.TokenizedDoc] = []
    tok_sum = 0
    cursor = 0
    while tok_sum < target_tokens and cursor < len(raw_docs):
        need_est_bytes = int((target_tokens - tok_sum) * 4.2) + 512_000
        batch: list[bsc.RawDoc] = []
        acc_b = 0
        while cursor < len(raw_docs) and acc_b < need_est_bytes and len(batch) < batch_limit:
            batch.append(raw_docs[cursor])
            acc_b += raw_docs[cursor].raw_bytes
            cursor += 1
        if not batch:
            break
        enc = bsc.encode_docs(batch, tokenizer, eos_id, vocab_size)
        for td in enc:
            td.domain = domain
            out.append(td)
            tok_sum += len(td.tokens)
            if tok_sum >= target_tokens:
                break
    return out, tok_sum


def pack_fresh_first_code_domain(
    *,
    domain: str,
    fresh_candidates: list[bsc.RawDoc],
    replay_candidates: list[bsc.RawDoc],
    target_tokens: int,
    max_replay_frac: float,
    seen_exp99: Exp99SeenIndex,
    tokenizer: Any,
    eos_id: int,
    vocab_size: int,
    seed: int,
    audit: Stage2bAudit,
) -> list[bsc.TokenizedDoc]:
    """Deduplicate fresh docs against EXP-0099, pack fresh first, then bounded curated replay."""
    rng = random.Random(seed + bsc.stable_seed_offset(domain))
    fresh_only: list[bsc.RawDoc] = []
    seen_in_new: list[bsc.RawDoc] = []
    for d in fresh_candidates:
        if seen_exp99.is_seen(d.format_text(), sha256=d.sha256):
            audit.exp99_seen_filtered_for_fresh += 1
            seen_in_new.append(d)
        else:
            fresh_only.append(d)

    # Round-robin across fresh repos so small gold repos are never starved.
    ordered_fresh = bsc._round_robin_by_source(fresh_only, rng)
    chosen, got_fresh = _encode_up_to_target(
        ordered_fresh, target_tokens, domain, tokenizer, eos_id, vocab_size
    )
    used_shas = {td.sha256 for td in chosen}

    remaining = target_tokens - got_fresh
    max_replay = int(target_tokens * max_replay_frac)
    replay_budget = min(remaining, max_replay)
    got_replay = 0
    if replay_budget > 0:
        rpool = [
            d for d in (replay_candidates + seen_in_new)
            if d.sha256 not in used_shas
        ]
        # Prefer high-priority core anchors (zeller_local, zig compiler/stdlib, tt_metal),
        # shuffled deterministically within each priority tier.
        rpool.sort(key=lambda d: (-d.priority, rng.random()))
        # Keep replay non-redundant with duplicate SHAs inside rpool.
        dedup_rpool: list[bsc.RawDoc] = []
        rseen: set[str] = set()
        for d in rpool:
            if d.sha256 not in rseen:
                rseen.add(d.sha256)
                dedup_rpool.append(d)
        replay_tok, got_replay = _encode_up_to_target(
            dedup_rpool, replay_budget, domain, tokenizer, eos_id, vocab_size
        )
        chosen.extend(replay_tok)
        audit.exp99_seen_kept_replay += len(replay_tok)

    LOGGER.info(
        "[%s] packed %s tok (target=%s): fresh=%s (%.1f%%) | replay=%s | fresh_pool_docs=%d",
        domain,
        f"{got_fresh + got_replay:,}",
        f"{target_tokens:,}",
        f"{got_fresh:,}",
        100.0 * got_fresh / max(got_fresh + got_replay, 1),
        f"{got_replay:,}",
        len(fresh_only),
    )
    return chosen


def pack_hf_domain_balanced(
    *,
    domain: str,
    docs: list[bsc.RawDoc],
    hf_specs: tuple[Stage2bHfSpec, ...],
    domain_target: int,
    tokenizer: Any,
    eos_id: int,
    vocab_size: int,
    seed: int,
) -> list[bsc.TokenizedDoc]:
    """Pack fresh HF docs respecting sub-source targets with priority ordering and spillover."""
    rng = random.Random(seed + bsc.stable_seed_offset(domain) + 17)
    by_sub: dict[str, list[bsc.RawDoc]] = defaultdict(list)
    for d in docs:
        by_sub[d.sub_source].append(d)
    for slist in by_sub.values():
        slist.sort(key=lambda d: (-d.priority, rng.random()))

    dom_specs = [s for s in hf_specs if s.domain == domain]
    chosen: list[bsc.TokenizedDoc] = []
    used_shas: set[str] = set()
    spillover: list[bsc.RawDoc] = []
    total_tok = 0

    for spec in dom_specs:
        pool = by_sub.get(spec.name, [])
        if not pool:
            continue
        take_target = spec.target_train_tokens if not spec.exhaust_fresh else max(spec.target_train_tokens, 50_000_000)
        enc_sub, got_sub = _encode_up_to_target(
            pool, take_target, domain, tokenizer, eos_id, vocab_size
        )
        for td in enc_sub:
            if td.sha256 in used_shas:
                continue
            used_shas.add(td.sha256)
            chosen.append(td)
            total_tok += len(td.tokens)
        # Keep unconsumed tail docs for spillover if another sub-source fell short.
        if got_sub < take_target:
            continue
        approx_used = len(enc_sub)
        if approx_used < len(pool):
            spillover.extend(pool[approx_used:])

    if total_tok < domain_target and spillover:
        spill_rem = [d for d in spillover if d.sha256 not in used_shas]
        spill_rem.sort(key=lambda d: (-d.priority, rng.random()))
        enc_sp, _ = _encode_up_to_target(
            spill_rem, domain_target - total_tok, domain, tokenizer, eos_id, vocab_size
        )
        for td in enc_sp:
            if td.sha256 in used_shas:
                continue
            used_shas.add(td.sha256)
            chosen.append(td)
            total_tok += len(td.tokens)

    sub_cnt: Counter[str] = Counter()
    for td in chosen:
        sub_cnt[td.sub_source] += len(td.tokens)
    LOGGER.info(
        "[%s] packed %s fresh tok (target=%s) | sub=%s",
        domain,
        f"{total_tok:,}",
        f"{domain_target:,}",
        dict(sub_cnt),
    )
    return chosen


def pack_triton_replay(
    seed_docs: list[bsc.RawDoc],
    oss_docs: list[bsc.RawDoc],
    *,
    target_tokens: int,
    seen_exp99: Exp99SeenIndex,
    tokenizer: Any,
    eos_id: int,
    vocab_size: int,
    seed: int,
) -> list[bsc.TokenizedDoc]:
    """Pack pinned Triton seed JSONLs + fresh-first OSS Triton kernels up to target."""
    rng = random.Random(seed + 701)
    chosen: list[bsc.TokenizedDoc] = []
    used_shas: set[str] = set()
    got = 0

    enc_seed = bsc.encode_docs(seed_docs, tokenizer, eos_id, vocab_size)
    for td in enc_seed:
        td.domain = "triton_replay"
        used_shas.add(td.sha256)
        chosen.append(td)
        got += len(td.tokens)

    rem = target_tokens - got
    if rem > 0:
        fresh_oss = [
            d for d in oss_docs
            if d.sha256 not in used_shas and not seen_exp99.is_seen(d.format_text(), sha256=d.sha256)
        ]
        seen_oss = [
            d for d in oss_docs
            if d.sha256 not in used_shas and seen_exp99.is_seen(d.format_text(), sha256=d.sha256)
        ]
        ordered = bsc._round_robin_by_source(fresh_oss, rng) + bsc._round_robin_by_source(seen_oss, rng)
        enc_oss, got_oss = _encode_up_to_target(
            ordered, rem, "triton_replay", tokenizer, eos_id, vocab_size
        )
        chosen.extend(enc_oss)
        got += got_oss

    LOGGER.info("[triton_replay] packed %s tok (target=%s, seed_docs=%d)", f"{got:,}", f"{target_tokens:,}", len(enc_seed))
    return chosen


def sample_wave2_replay_stage2b(
    wave2_dir: Path,
    target_tokens: int,
    *,
    eos_id: int,
    vocab_size: int,
    seed: int,
    tokenizer: Any,
    blocklist: bsc.FrozenValBlocklist | None,
    audit: Stage2bAudit,
) -> list[bsc.TokenizedDoc]:
    """Sample complete EOS-delimited wave2 docs filtered by STAGE2B_SEALED_MARKERS + blocklist."""
    import numpy as np

    train_shard = wave2_dir / "train" / "shard_00000.bin"
    if not train_shard.is_file():
        LOGGER.warning("[web_replay] wave2 shard missing: %s", train_shard)
        return []
    arr = np.fromfile(train_shard, dtype="<u4")
    if int(arr.max()) >= vocab_size:
        raise ValueError(f"Wave2 shard token ID {int(arr.max())} >= {vocab_size}")
    eos_positions = np.where(arr == eos_id)[0]
    docs: list[Any] = []
    start = 0
    for pos in eos_positions:
        end = int(pos) + 1
        if end > start:
            docs.append(arr[start:end].copy())
        start = end

    rng = random.Random(seed + 1999)
    rng.shuffle(docs)

    selected: list[bsc.TokenizedDoc] = []
    total = 0
    cursor = 0
    batch_sz = 256
    while total < target_tokens and cursor < len(docs):
        batch = docs[cursor : cursor + batch_sz]
        cursor += batch_sz
        decoded = tokenizer.decode_batch(
            [[int(t) for t in d_arr[:-1]] for d_arr in batch],
            skip_special_tokens=True,
        )
        for j, d_arr in enumerate(batch):
            if total >= target_tokens:
                break
            txt = decoded[j]
            if contains_sealed_marker_stage2b(txt) is not None:
                audit.wave2_sealed_filtered += 1
                audit.sealed_hits_removed += 1
                continue
            if blocklist is not None and blocklist.match_reason(txt):
                audit.wave2_val_filtered += 1
                audit.frozen_val_filtered += 1
                continue
            sha = hashlib.sha256(d_arr.tobytes()).hexdigest()
            selected.append(
                bsc.TokenizedDoc(
                    domain="web_replay",
                    source="wave2_10m_goldilocks_iclm",
                    rel_path=f"train_doc_{cursor}_{j}",
                    sha256=f"wave2tok:{sha}",
                    tokens=d_arr,
                    text_bytes=0,
                    sub_source="wave2_bin",
                )
            )
            total += len(d_arr)
    LOGGER.info("[web_replay/wave2_bin] sampled %d docs (%s tok)", len(selected), f"{total:,}")
    return selected


# ===========================================================================
# Post-Write Decoded Audit + Independent Freshness Audit
# ===========================================================================

def audit_stage2b_shards_decoded(
    output_dir: Path,
    train_shards: list[str],
    tokenizer: Any,
    eos_id: int,
    blocklist: bsc.FrozenValBlocklist | None,
    seen_exp99: Exp99SeenIndex | None,
    batch_size: int = 512,
) -> dict[str, Any]:
    """Decode every EOS-delimited doc in written train shards to verify firewall & freshness."""
    import numpy as np

    t0 = time.monotonic()
    carry: Any = np.empty(0, dtype="<u4")
    batch_ids: list[list[int]] = []
    batch_tok_lens: list[int] = []
    batch_tok_shas: list[str] = []
    docs_checked = 0
    total_tokens_decoded = 0
    fresh_docs = 0
    fresh_tokens = 0
    replay_docs = 0
    replay_tokens = 0
    sealed_hits = 0
    sealed_samples: list[str] = []
    overlap_hits = 0
    overlap_reasons: Counter[str] = Counter()

    def _flush() -> None:
        nonlocal docs_checked, total_tokens_decoded, fresh_docs, fresh_tokens
        nonlocal replay_docs, replay_tokens, sealed_hits, overlap_hits
        if not batch_ids:
            return
        texts = tokenizer.decode_batch(batch_ids, skip_special_tokens=True)
        for txt, tlen, tsha in zip(texts, batch_tok_lens, batch_tok_shas, strict=True):
            docs_checked += 1
            total_tokens_decoded += tlen
            hit = contains_sealed_marker_stage2b(txt)
            if hit is not None:
                sealed_hits += 1
                if len(sealed_samples) < 5:
                    sealed_samples.append(hit)
            if blocklist is not None:
                reason = blocklist.match_reason(txt)
                if reason is not None:
                    overlap_hits += 1
                    overlap_reasons[reason] += 1
            if seen_exp99 is not None:
                if seen_exp99.is_seen(txt, token_sha=tsha):
                    replay_docs += 1
                    replay_tokens += tlen
                else:
                    fresh_docs += 1
                    fresh_tokens += tlen
        batch_ids.clear()
        batch_tok_lens.clear()
        batch_tok_shas.clear()

    for rel in train_shards:
        arr = np.fromfile(output_dir / rel, dtype="<u4")
        if len(carry) > 0:
            arr = np.concatenate([carry, arr])
        eos_pos = np.where(arr == eos_id)[0]
        start = 0
        for pos in eos_pos:
            end = int(pos)
            if end > start:
                doc_arr = arr[start:end]
                doc_with_eos = arr[start : end + 1]
                batch_ids.append(doc_arr.tolist())
                batch_tok_lens.append(len(doc_with_eos))
                batch_tok_shas.append(hashlib.sha256(doc_with_eos.tobytes()).hexdigest())
                if len(batch_ids) >= batch_size:
                    _flush()
            start = end + 1
        carry = arr[start:].copy() if start < len(arr) else np.empty(0, dtype="<u4")

    if len(carry) > 0:
        batch_ids.append(carry.tolist())
        batch_tok_lens.append(len(carry))
        batch_tok_shas.append(hashlib.sha256(carry.tobytes()).hexdigest())
    _flush()

    elapsed = time.monotonic() - t0
    res: dict[str, Any] = {
        "decoded_docs_checked": docs_checked,
        "decoded_tokens_checked": total_tokens_decoded,
        "sealed_hits": sealed_hits,
        "sealed_samples": sealed_samples,
        "train_val_overlap_hits": overlap_hits,
        "overlap_reasons": dict(overlap_reasons),
        "elapsed_sec": round(elapsed, 2),
    }
    if seen_exp99 is not None:
        res["fresh_docs"] = fresh_docs
        res["replay_docs"] = replay_docs
        res["fresh_tokens"] = fresh_tokens
        res["replay_tokens"] = replay_tokens
        res["fresh_vs_exp99_pct"] = round(
            100.0 * fresh_tokens / max(total_tokens_decoded, 1), 2
        )
    LOGGER.info("Stage-2b decoded audit finished in %.1fs: %s", elapsed, res)
    return res


def compute_domain_freshness(
    ordered_docs: list[bsc.TokenizedDoc],
    aligned_total: int,
    fresh_sha_map: dict[str, bool],
) -> dict[str, Any]:
    """Compute exact per-domain fresh vs replay tokens matching aligned_total truncation."""
    per_dom_total: Counter[str] = Counter()
    per_dom_fresh: Counter[str] = Counter()
    rem = aligned_total
    for doc in ordered_docs:
        if rem <= 0:
            break
        take = min(len(doc.tokens), rem)
        per_dom_total[doc.domain] += take
        if fresh_sha_map.get(doc.sha256, True):
            per_dom_fresh[doc.domain] += take
        rem -= take

    tot = sum(per_dom_total.values())
    fr = sum(per_dom_fresh.values())
    by_domain: dict[str, dict[str, Any]] = {}
    for dom in STAGE2B_DOMAIN_ORDER:
        dt = int(per_dom_total.get(dom, 0))
        if dt == 0:
            continue
        df = int(per_dom_fresh.get(dom, 0))
        by_domain[dom] = {
            "total_tokens": dt,
            "fresh_tokens": df,
            "replay_tokens": dt - df,
            "fresh_pct": round(100.0 * df / max(dt, 1), 2),
        }
    return {
        "overall": {
            "total_tokens": int(tot),
            "fresh_tokens": int(fr),
            "replay_tokens": int(tot - fr),
            "fresh_pct": round(100.0 * fr / max(tot, 1), 2),
        },
        "by_domain": by_domain,
    }


def _load_tokenizer(tok_path: Path) -> tuple[Any, int, int]:
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(tok_path))
    vocab_size = tokenizer.get_vocab_size()
    eos_id = tokenizer.token_to_id("<|endoftext|>")
    if eos_id is None:
        eos_id = bsc.DEFAULT_EOS_ID
    if vocab_size != bsc.EXPECTED_VOCAB_SIZE or eos_id != bsc.DEFAULT_EOS_ID:
        raise ValueError(
            f"Unexpected tokenizer geometry: vocab_size={vocab_size}, eos_id={eos_id}"
        )
    return tokenizer, vocab_size, eos_id


def _copy_and_record_frozen_vals(
    freeze_val_from: Path,
    staging_dir: Path,
    blocklist: bsc.FrozenValBlocklist,
) -> tuple[dict[str, dict[str, Any]], list[str]]:
    val_domains_manifest: dict[str, dict[str, Any]] = {}
    subdirs: list[str] = []
    for dom in bsc.FROZEN_VAL_DOMAINS:
        vdir_name = f"val_{dom}"
        vdir = staging_dir / vdir_name
        vdir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(freeze_val_from / vdir_name / "shard_00000.bin", vdir / "shard_00000.bin")
        subdirs.append(vdir_name)
        val_domains_manifest[dom] = dict(blocklist.val_domains_meta[dom])
    return val_domains_manifest, subdirs


def _resolve_synth_path(arg_synth: str | None) -> Path | None:
    if arg_synth:
        p = Path(arg_synth)
        if not p.is_file():
            raise FileNotFoundError(f"Explicit --synth-jsonl missing: {p}")
        return p
    if DEFAULT_SYNTH_JSONL.is_file():
        LOGGER.info("Auto-detected verified synth JSONL: %s", DEFAULT_SYNTH_JSONL)
        return DEFAULT_SYNTH_JSONL
    return None


# ===========================================================================
# Fast --repack-only Mode (Blend --synth-jsonl into existing Stage-2b Corpus)
# ===========================================================================

def repack_with_synth(args: argparse.Namespace) -> dict[str, Any]:
    """Blend --synth-jsonl into an existing Stage-2b dataset without re-cloning or re-downloading."""
    import numpy as np

    t_start = time.monotonic()
    output_dir = Path(args.output_dir)
    manifest_path = output_dir / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"--repack-only requires existing manifest: {manifest_path}")
    old_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    synth_path = _resolve_synth_path(args.synth_jsonl)
    if synth_path is None:
        raise ValueError("--repack-only requires --synth-jsonl (or existing default verified synth JSONL)")

    os.environ.setdefault("TOKENIZERS_PARALLELISM", "true")
    tokenizer, vocab_size, eos_id = _load_tokenizer(Path(args.tokenizer_path))
    freeze_val_from = Path(args.freeze_val_from)
    blocklist = bsc.load_frozen_val_set(freeze_val_from, tokenizer, eos_id, vocab_size, args.seq_len)
    seen_exp99 = load_seen_exp99_index(Path(args.exp99_dir), tokenizer, eos_id)
    audit = Stage2bAudit()

    # Load existing EOS-delimited docs from Stage-2b train shards.
    existing_docs: list[bsc.TokenizedDoc] = []
    existing_shas: set[str] = set()
    carry: Any = np.empty(0, dtype="<u4")
    batch_arrs: list[Any] = []
    doc_idx = 0

    def _flush_existing() -> None:
        nonlocal doc_idx
        if not batch_arrs:
            return
        decoded = tokenizer.decode_batch(
            [[int(t) for t in a[:-1]] if int(a[-1]) == eos_id else [int(t) for t in a] for a in batch_arrs],
            skip_special_tokens=True,
        )
        for a, txt in zip(batch_arrs, decoded, strict=True):
            sha = bsc.sha256_text(txt.rstrip())
            existing_shas.add(sha)
            existing_shas.add(bsc.sha256_text(txt.strip()))
            existing_docs.append(
                bsc.TokenizedDoc(
                    domain="stage2b_base",
                    source="stage2b_existing",
                    rel_path=f"doc_{doc_idx}",
                    sha256=f"base:{doc_idx}:{sha[:16]}",
                    tokens=a,
                    text_bytes=0,
                    sub_source="stage2b_existing",
                )
            )
            doc_idx += 1
        batch_arrs.clear()

    for rel in old_manifest["train_shards"]:
        arr = np.fromfile(output_dir / rel, dtype="<u4")
        if len(carry) > 0:
            arr = np.concatenate([carry, arr])
        eos_pos = np.where(arr == eos_id)[0]
        start = 0
        for pos in eos_pos:
            end = int(pos) + 1
            if end > start:
                batch_arrs.append(arr[start:end].copy())
                if len(batch_arrs) >= 512:
                    _flush_existing()
            start = end
        carry = arr[start:].copy() if start < len(arr) else np.empty(0, dtype="<u4")
    if len(carry) > 0:
        batch_arrs.append(carry.copy())
    _flush_existing()

    synth_raw = collect_synth_jsonl(
        synth_path,
        max_bytes=DEFAULT_STAGE2B_SINGLE_DOC_MAX_BYTES,
        blocklist=blocklist,
        audit=audit,
    )
    synth_dedup = [
        d for d in synth_raw
        if d.sha256 not in existing_shas and bsc.sha256_text(d.text.strip()) not in existing_shas
    ]
    synth_tok_once = bsc.encode_docs(synth_dedup, tokenizer, eos_id, vocab_size)
    repeat = max(1, int(args.synth_repeat))
    synth_tok: list[bsc.TokenizedDoc] = []
    for rep in range(repeat):
        for td in synth_tok_once:
            synth_tok.append(
                bsc.TokenizedDoc(
                    domain="synth_cpt",
                    source=td.source,
                    rel_path=f"{td.rel_path}#r{rep}",
                    sha256=f"{td.sha256}:r{rep}",
                    tokens=td.tokens,
                    text_bytes=td.text_bytes,
                    sub_source=td.sub_source,
                )
            )

    ordered = bsc.interleave_domains({"stage2b_base": existing_docs, "synth_cpt": synth_tok}, seed=args.seed)
    staging_dir = output_dir / f".staging_repack_{os.getpid()}"
    if staging_dir.exists():
        shutil.rmtree(staging_dir)
    staging_dir.mkdir(parents=True, exist_ok=True)
    try:
        shard_names, total_tokens, domain_counts, max_id = bsc.write_train_shards(
            ordered_docs=ordered,
            train_dir=staging_dir / "train",
            shard_tokens=args.shard_tokens,
            seq_len=args.seq_len,
            vocab_size=vocab_size,
        )
        val_domains_manifest, val_subdirs = _copy_and_record_frozen_vals(
            freeze_val_from, staging_dir, blocklist
        )
        decoded_audit = audit_stage2b_shards_decoded(
            staging_dir, shard_names, tokenizer, eos_id, blocklist, seen_exp99
        )
        if decoded_audit["sealed_hits"] != 0:
            raise AssertionError(f"Repack decoded audit found sealed hits: {decoded_audit}")
        if decoded_audit["train_val_overlap_hits"] != 0:
            raise AssertionError(f"Repack decoded audit found val overlap: {decoded_audit}")

        new_manifest = dict(old_manifest)
        new_manifest["train_tokens"] = int(total_tokens)
        new_manifest["train_shards"] = shard_names
        new_manifest["val_domains"] = val_domains_manifest
        new_manifest["synth_slot"] = {
            "path": str(synth_path),
            "repeat": repeat,
            "unique_docs_added": len(synth_tok_once),
            "tokens_added": int(domain_counts.get("synth_cpt", 0)),
            "sealed_removed": audit.synth_sealed_removed,
            "val_filtered": audit.synth_val_filtered,
        }
        dom_toks = dict(new_manifest.get("domain_train_tokens", {}))
        dom_toks["synth_cpt"] = int(dom_toks.get("synth_cpt", 0)) + int(domain_counts.get("synth_cpt", 0))
        new_manifest["domain_train_tokens"] = dom_toks
        dedup_audit = dict(new_manifest.get("dedup_audit", {}))
        dedup_audit["max_token_id_seen"] = int(max_id)
        dedup_audit["full_decoded_audit"] = decoded_audit
        new_manifest["dedup_audit"] = dedup_audit
        (staging_dir / "manifest.json").write_text(
            json.dumps(new_manifest, indent=2) + "\n", encoding="utf-8"
        )
        bsc.verify_dataset_dir(
            staging_dir,
            vocab_size=vocab_size,
            seq_len=args.seq_len,
            shard_tokens=args.shard_tokens,
            freeze_val_from=freeze_val_from,
        )
        bsc._atomic_swap_dirs(staging_dir, output_dir, ["train", *val_subdirs])
    except Exception:
        shutil.rmtree(staging_dir, ignore_errors=True)
        raise

    LOGGER.info(
        "REPACK DONE in %.1fs: %s tokens (+%s synth_cpt) | fresh_pct=%.2f%% | overlap=0 | sealed=0",
        time.monotonic() - t_start,
        f"{total_tokens:,}",
        f"{domain_counts.get('synth_cpt', 0):,}",
        decoded_audit.get("fresh_vs_exp99_pct", -1.0),
    )
    return new_manifest


# ===========================================================================
# Main Stage-2b Full Build Pipeline
# ===========================================================================

def build_stage2b_corpus(args: argparse.Namespace) -> dict[str, Any]:
    t_start = time.monotonic()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    freeze_val_from = Path(args.freeze_val_from)
    exp99_dir = Path(args.exp99_dir)
    if freeze_val_from.resolve() == output_dir.resolve() or exp99_dir.resolve() == output_dir.resolve():
        raise ValueError("--output-dir must be distinct from --freeze-val-from and --exp99-dir")

    os.environ.setdefault("TOKENIZERS_PARALLELISM", "true")
    tokenizer, vocab_size, eos_id = _load_tokenizer(Path(args.tokenizer_path))
    LOGGER.info(
        "Stage-2b build: out=%s | freeze_val_from=%s | exp99_dir=%s | sealed_markers=%d",
        output_dir,
        freeze_val_from,
        exp99_dir,
        len(STAGE2B_SEALED_MARKERS),
    )

    blocklist = bsc.load_frozen_val_set(freeze_val_from, tokenizer, eos_id, vocab_size, args.seq_len)
    seen_exp99 = load_seen_exp99_index(exp99_dir, tokenizer, eos_id)
    audit = Stage2bAudit()

    # 1. Collect all fresh repos (into raw_repos_stage2b/), read-only raw_repos/ chunks+replay,
    #    fresh HF datasets, Triton seed JSONLs, and optional verified synth JSONL.
    new_repo_docs = collect_new_repos_stage2b(
        Path(args.raw_repos_stage2b_dir),
        clone_workers=args.clone_workers,
        skip_clone=args.skip_clone,
        force_clone=args.force_clone,
        audit=audit,
        blocklist=blocklist,
    )
    oversized_chunks, replay_pool, triton_oss = collect_existing_repos_and_local(
        Path(args.raw_repos_dir),
        Path(args.zeller_dir),
        audit=audit,
        blocklist=blocklist,
    )
    hf_docs = collect_hf_stage2b(
        HF_STAGE2B_SPECS,
        Path(args.raw_hf_dir),
        seed=args.seed,
        hf_workers=args.hf_workers,
        sample_factor=args.hf_sample_factor,
        max_bytes=DEFAULT_STAGE2B_SINGLE_DOC_MAX_BYTES,
        seen_exp99=seen_exp99,
        blocklist=blocklist,
        audit=audit,
    )
    triton_seed_docs = collect_triton_seed_stage2b(
        Path(args.seed_dir),
        max_bytes=DEFAULT_STAGE2B_SINGLE_DOC_MAX_BYTES,
        blocklist=blocklist,
        audit=audit,
    )

    synth_path = _resolve_synth_path(args.synth_jsonl)
    synth_raw: list[bsc.RawDoc] = []
    if synth_path is not None:
        synth_raw = collect_synth_jsonl(
            synth_path,
            max_bytes=DEFAULT_STAGE2B_SINGLE_DOC_MAX_BYTES,
            blocklist=blocklist,
            audit=audit,
        )

    # 2. Global SHA-256 deduplication across ALL raw candidate buckets (preserving bucket keys).
    global_raw_buckets: dict[str, list[bsc.RawDoc]] = {
        "zig_fresh": new_repo_docs["zig"] + oversized_chunks["zig"],
        "cuda_fresh": new_repo_docs["cuda"] + oversized_chunks["cuda"],
        "tt_fresh": new_repo_docs["tt"] + oversized_chunks["tt"],
        "math": hf_docs.get("math", []),
        "code_systems": hf_docs.get("code_systems", []),
        "science": hf_docs.get("science", []),
        "web_fresh": hf_docs.get("web_replay", []),
        "triton_seed": triton_seed_docs,
        "triton_oss": triton_oss,
        "synth_cpt": synth_raw,
    }
    flat_tagged: list[tuple[str, bsc.RawDoc]] = [
        (bucket, doc) for bucket, dlist in global_raw_buckets.items() for doc in dlist
    ]
    flat_tagged.sort(key=lambda pair: (-pair[1].priority, pair[0], pair[1].source, pair[1].rel_path))
    seen_global_sha: set[str] = set()
    deduped: dict[str, list[bsc.RawDoc]] = {k: [] for k in global_raw_buckets}
    for bucket, doc in flat_tagged:
        if doc.sha256 in seen_global_sha:
            audit.duplicates_removed += 1
            continue
        seen_global_sha.add(doc.sha256)
        deduped[bucket].append(doc)
    LOGGER.info(
        "After global SHA-256 dedup (removed=%d): %s",
        audit.duplicates_removed,
        {k: len(v) for k, v in deduped.items()},
    )

    # Also drop any replay doc that duplicates a fresh doc inside the same domain? Handled inside
    # pack_fresh_first_code_domain via used_shas.

    # 3. Tokenize & pack every domain with fresh-first priority and bounded replay.
    train_by_domain: dict[str, list[bsc.TokenizedDoc]] = {}
    train_by_domain["zig"] = pack_fresh_first_code_domain(
        domain="zig",
        fresh_candidates=deduped["zig_fresh"],
        replay_candidates=replay_pool["zig"],
        target_tokens=DOMAIN_TARGETS_STAGE2B["zig"],
        max_replay_frac=MAX_ZIG_REPLAY_FRAC,
        seen_exp99=seen_exp99,
        tokenizer=tokenizer,
        eos_id=eos_id,
        vocab_size=vocab_size,
        seed=args.seed,
        audit=audit,
    )
    train_by_domain["cuda"] = pack_fresh_first_code_domain(
        domain="cuda",
        fresh_candidates=deduped["cuda_fresh"],
        replay_candidates=replay_pool["cuda"],
        target_tokens=DOMAIN_TARGETS_STAGE2B["cuda"],
        max_replay_frac=0.05,
        seen_exp99=seen_exp99,
        tokenizer=tokenizer,
        eos_id=eos_id,
        vocab_size=vocab_size,
        seed=args.seed,
        audit=audit,
    )
    train_by_domain["tt"] = pack_fresh_first_code_domain(
        domain="tt",
        fresh_candidates=deduped["tt_fresh"],
        replay_candidates=replay_pool["tt"],
        target_tokens=DOMAIN_TARGETS_STAGE2B["tt"],
        max_replay_frac=0.45,
        seen_exp99=seen_exp99,
        tokenizer=tokenizer,
        eos_id=eos_id,
        vocab_size=vocab_size,
        seed=args.seed,
        audit=audit,
    )

    for hf_dom in ("math", "code_systems", "science"):
        train_by_domain[hf_dom] = pack_hf_domain_balanced(
            domain=hf_dom,
            docs=deduped[hf_dom],
            hf_specs=HF_STAGE2B_SPECS,
            domain_target=DOMAIN_TARGETS_STAGE2B[hf_dom],
            tokenizer=tokenizer,
            eos_id=eos_id,
            vocab_size=vocab_size,
            seed=args.seed,
        )

    train_by_domain["triton_replay"] = pack_triton_replay(
        seed_docs=deduped["triton_seed"],
        oss_docs=deduped["triton_oss"],
        target_tokens=DOMAIN_TARGETS_STAGE2B["triton_replay"],
        seen_exp99=seen_exp99,
        tokenizer=tokenizer,
        eos_id=eos_id,
        vocab_size=vocab_size,
        seed=args.seed,
    )

    wave2_docs = sample_wave2_replay_stage2b(
        Path(args.wave2_dir),
        target_tokens=args.wave2_replay_tokens,
        eos_id=eos_id,
        vocab_size=vocab_size,
        seed=args.seed,
        tokenizer=tokenizer,
        blocklist=blocklist,
        audit=audit,
    )
    web_fresh_target = max(0, DOMAIN_TARGETS_STAGE2B["web_replay"] - sum(len(d.tokens) for d in wave2_docs))
    web_fresh_tok = pack_hf_domain_balanced(
        domain="web_replay",
        docs=deduped["web_fresh"],
        hf_specs=HF_STAGE2B_SPECS,
        domain_target=web_fresh_target,
        tokenizer=tokenizer,
        eos_id=eos_id,
        vocab_size=vocab_size,
        seed=args.seed,
    )
    train_by_domain["web_replay"] = web_fresh_tok + wave2_docs

    if deduped["synth_cpt"]:
        repeat = max(1, int(args.synth_repeat))
        enc_once = bsc.encode_docs(deduped["synth_cpt"], tokenizer, eos_id, vocab_size)
        synth_tok: list[bsc.TokenizedDoc] = []
        for rep in range(repeat):
            for td in enc_once:
                synth_tok.append(
                    bsc.TokenizedDoc(
                        domain="synth_cpt",
                        source=td.source,
                        rel_path=f"{td.rel_path}#r{rep}",
                        sha256=f"{td.sha256}:r{rep}",
                        tokens=td.tokens,
                        text_bytes=td.text_bytes,
                        sub_source=td.sub_source,
                    )
                )
        train_by_domain["synth_cpt"] = synth_tok
        LOGGER.info(
            "[synth_cpt] packed %s tokens (repeat=%d, unique_docs=%d)",
            f"{sum(len(d.tokens) for d in synth_tok):,}",
            repeat,
            len(enc_once),
        )

    # 4. Compute exact per-doc freshness flags & enforce cross-domain uniqueness + zero val overlap.
    fresh_sha_map: dict[str, bool] = {}
    all_train_shas: set[str] = set()
    dup_across_doms = 0
    for dom, tdocs in train_by_domain.items():
        kept: list[bsc.TokenizedDoc] = []
        for td in tdocs:
            if not td.sha256.startswith("wave2tok:") and ":r" not in td.sha256:
                if td.sha256 in all_train_shas:
                    dup_across_doms += 1
                    continue
                all_train_shas.add(td.sha256)
            if td.sha256.startswith("wave2tok:"):
                tsha = td.sha256.split(":", 1)[1]
                fresh_sha_map[td.sha256] = tsha not in seen_exp99.token_shas
            elif dom in {"math", "code_systems", "science"}:
                # Already filtered by seen_exp99.is_seen during HF collection.
                fresh_sha_map[td.sha256] = True
            elif dom == "web_replay":
                fresh_sha_map[td.sha256] = True
            elif dom == "synth_cpt":
                base_sha = td.sha256.split(":r", 1)[0]
                fresh_sha_map[td.sha256] = base_sha not in seen_exp99.exact_shas
            else:
                fresh_sha_map[td.sha256] = (
                    td.sha256 not in seen_exp99.exact_shas
                )
            kept.append(td)
        train_by_domain[dom] = kept

    if dup_across_doms:
        LOGGER.info("Removed %d cross-domain replay duplicate docs before packing", dup_across_doms)

    # Refine fresh_sha_map for code/triton domains against EXP-0099 decoded text exactly
    # (catches header/whitespace/line-stripped matches in replay/seed pools).
    for dom in ("zig", "cuda", "tt", "triton_replay"):
        tdocs = train_by_domain[dom]
        if not tdocs:
            continue
        batch_sz = 512
        for start in range(0, len(tdocs), batch_sz):
            chunk = tdocs[start : start + batch_sz]
            decoded = tokenizer.decode_batch(
                [d.tokens[:-1].tolist() for d in chunk],
                skip_special_tokens=True,
            )
            for td, txt in zip(chunk, decoded, strict=True):
                fresh_sha_map[td.sha256] = not seen_exp99.is_seen(txt, sha256=td.sha256)

    val_sha_union = blocklist.exact_shas | blocklist.line_stripped_shas
    pre_overlap = {s for s in all_train_shas if s in val_sha_union}
    if pre_overlap:
        raise AssertionError(f"PRE-WRITE FIREWALL VIOLATION: overlap={len(pre_overlap)}")

    # 5. Interleave smoothly, write atomically into staging, copy 6 frozen val shards verbatim,
    #    run full decoded post-write firewall & freshness audit, verify, and swap into place.
    ordered_train = bsc.interleave_domains(train_by_domain, seed=args.seed)
    staging_dir = output_dir / f".staging_{os.getpid()}"
    if staging_dir.exists():
        shutil.rmtree(staging_dir)
    staging_dir.mkdir(parents=True, exist_ok=True)

    source_breakdown: dict[str, dict[str, int]] = {}
    subsource_breakdown: dict[str, dict[str, int]] = {}
    try:
        shard_names, total_train_tokens, domain_train_tokens, max_train_id = bsc.write_train_shards(
            ordered_docs=ordered_train,
            train_dir=staging_dir / "train",
            shard_tokens=args.shard_tokens,
            seq_len=args.seq_len,
            vocab_size=vocab_size,
            source_breakdown_out=source_breakdown,
            subsource_breakdown_out=subsource_breakdown,
        )
        freshness_by_domain = compute_domain_freshness(
            ordered_train, total_train_tokens, fresh_sha_map
        )
        val_domains_manifest, val_subdirs = _copy_and_record_frozen_vals(
            freeze_val_from, staging_dir, blocklist
        )

        decoded_audit = audit_stage2b_shards_decoded(
            output_dir=staging_dir,
            train_shards=shard_names,
            tokenizer=tokenizer,
            eos_id=eos_id,
            blocklist=blocklist,
            seen_exp99=seen_exp99,
        )
        if decoded_audit["sealed_hits"] != 0:
            raise AssertionError(f"Decoded audit found sealed hits: {decoded_audit}")
        if decoded_audit["train_val_overlap_hits"] != 0:
            raise AssertionError(f"Decoded audit found train/val overlap: {decoded_audit}")

        manifest: dict[str, Any] = {
            "version": 3,
            "scale": "stage2b_250m",
            "name": "osai-kernel2-stage2b-250m-v1",
            "tokenizer": str(args.tokenizer_path),
            "vocab_size": int(vocab_size),
            "eos_id": int(eos_id),
            "seq_len": int(args.seq_len),
            "train_tokens": int(total_train_tokens),
            "train_shards": shard_names,
            "domain_train_tokens": {
                k: int(domain_train_tokens.get(k, 0))
                for k in STAGE2B_DOMAIN_ORDER
                if domain_train_tokens.get(k, 0) > 0
            },
            "breakdown": {
                "repo_tokens": source_breakdown,
                "subsource_tokens": subsource_breakdown,
            },
            "freshness_audit": freshness_by_domain,
            "val_domains": val_domains_manifest,
            "dedup_audit": {
                "train_val_sha_overlap": 0,
                "sealed_markers_count": len(STAGE2B_SEALED_MARKERS),
                "sealed_hits_removed": int(audit.sealed_hits_removed),
                "duplicates_removed": int(audit.duplicates_removed + dup_across_doms),
                "frozen_val_filtered": int(audit.frozen_val_filtered),
                "exp99_seen_filtered_for_fresh": int(audit.exp99_seen_filtered_for_fresh),
                "exp99_seen_kept_replay": int(audit.exp99_seen_kept_replay),
                "wave2_val_filtered": int(audit.wave2_val_filtered),
                "wave2_sealed_filtered": int(audit.wave2_sealed_filtered),
                "skipped_undersized": int(audit.skipped_undersized),
                "skipped_oversized": int(audit.skipped_oversized),
                "skipped_generated_or_fixture": int(audit.skipped_generated_or_fixture),
                "skipped_giant_table": int(audit.skipped_giant_table),
                "skipped_non_utf8": int(audit.skipped_non_utf8),
                "skipped_empty": int(audit.skipped_empty),
                "skipped_domain_quality": int(audit.skipped_domain_quality),
                "chunked_files": int(audit.chunked_files),
                "chunked_docs_emitted": int(audit.chunked_docs_emitted),
                "max_token_id_seen": int(max_train_id),
                "train_docs": len(ordered_train),
                "val_docs_used": blocklist.val_doc_counts,
                "frozen_val_blocklist": blocklist.stats(),
                "exp99_seen_index": seen_exp99.stats(),
                "full_decoded_audit": decoded_audit,
            },
            "sources": {
                "repos": audit.repo_status,
                "hf": audit.hf_source_stats,
                "seed_dir": str(args.seed_dir),
                "wave2_dir": str(args.wave2_dir),
                "raw_repos_dir": str(args.raw_repos_dir),
                "raw_repos_stage2b_dir": str(args.raw_repos_stage2b_dir),
            },
            "synth_slot": {
                "path": str(synth_path) if synth_path is not None else None,
                "repeat": int(args.synth_repeat) if synth_path is not None else 0,
                "docs_loaded": int(audit.synth_docs_loaded),
                "tokens_added": int(domain_train_tokens.get("synth_cpt", 0)),
                "sealed_removed": int(audit.synth_sealed_removed),
                "val_filtered": int(audit.synth_val_filtered),
            },
            "frozen_val_from": str(freeze_val_from),
            "exp99_dir": str(exp99_dir),
        }
        (staging_dir / "manifest.json").write_text(
            json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
        )
        verify_res = bsc.verify_dataset_dir(
            staging_dir,
            vocab_size=vocab_size,
            seq_len=args.seq_len,
            shard_tokens=args.shard_tokens,
            freeze_val_from=freeze_val_from,
        )
        bsc._atomic_swap_dirs(staging_dir, output_dir, ["train", *val_subdirs])
    except Exception:
        shutil.rmtree(staging_dir, ignore_errors=True)
        raise

    LOGGER.info(
        "STAGE-2B DONE in %.1fs: %s tokens across %d shards | fresh_pack=%.2f%% | fresh_decoded=%.2f%% | max_id=%d",
        time.monotonic() - t_start,
        f"{verify_res['train_tokens']:,}",
        verify_res["num_train_shards"],
        freshness_by_domain["overall"]["fresh_pct"],
        decoded_audit.get("fresh_vs_exp99_pct", -1.0),
        verify_res["global_max_token_id"],
    )
    return manifest


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", "--out-dir", dest="output_dir", default=str(DEFAULT_STAGE2B_OUTPUT_DIR))
    parser.add_argument("--freeze-val-from", default=str(DEFAULT_FREEZE_VAL_DIR))
    parser.add_argument("--exp99-dir", default=str(DEFAULT_EXP99_DIR))
    parser.add_argument("--tokenizer-path", default=str(bsc.DEFAULT_TOKENIZER_PATH))
    parser.add_argument("--raw-repos-dir", default=str(bsc.DEFAULT_RAW_REPOS_DIR))
    parser.add_argument("--raw-repos-stage2b-dir", default=str(DEFAULT_RAW_REPOS_STAGE2B_DIR))
    parser.add_argument("--raw-hf-dir", default=str(bsc.DEFAULT_RAW_HF_DIR))
    parser.add_argument("--zeller-dir", default=str(bsc.DEFAULT_ZELLER_DIR))
    parser.add_argument("--seed-dir", default=str(bsc.DEFAULT_SEED_DIR))
    parser.add_argument("--wave2-dir", default=str(bsc.DEFAULT_WAVE2_DIR))
    parser.add_argument("--synth-jsonl", default=None)
    parser.add_argument("--synth-repeat", type=int, default=1)
    parser.add_argument("--repack-only", action="store_true")
    parser.add_argument("--wave2-replay-tokens", type=int, default=WAVE2_BIN_REPLAY_TARGET_STAGE2B)
    parser.add_argument("--hf-sample-factor", type=float, default=DEFAULT_HF_SAMPLE_FACTOR_STAGE2B)
    parser.add_argument("--seed", type=int, default=20261228)
    parser.add_argument("--seq-len", type=int, default=bsc.DEFAULT_SEQ_LEN)
    parser.add_argument("--shard-tokens", type=int, default=bsc.DEFAULT_SHARD_TOKENS)
    parser.add_argument("--clone-workers", type=int, default=DEFAULT_STAGE2B_CLONE_WORKERS)
    parser.add_argument("--hf-workers", type=int, default=DEFAULT_STAGE2B_HF_WORKERS)
    parser.add_argument("--force-clone", action="store_true")
    parser.add_argument("--skip-clone", action="store_true")
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--log-level", default="INFO")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, str(args.log_level).upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(message)s",
    )
    if args.verify_only:
        out_dir = Path(args.output_dir)
        freeze_from = Path(args.freeze_val_from)
        tokenizer, vocab_size, eos_id = _load_tokenizer(Path(args.tokenizer_path))
        blocklist = bsc.load_frozen_val_set(freeze_from, tokenizer, eos_id, vocab_size, args.seq_len)
        seen_exp99 = load_seen_exp99_index(Path(args.exp99_dir), tokenizer, eos_id)
        summary = bsc.verify_dataset_dir(
            out_dir,
            vocab_size=vocab_size,
            seq_len=args.seq_len,
            shard_tokens=args.shard_tokens,
            freeze_val_from=freeze_from,
        )
        manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
        decoded = audit_stage2b_shards_decoded(
            out_dir, manifest["train_shards"], tokenizer, eos_id, blocklist, seen_exp99
        )
        if decoded["sealed_hits"] != 0:
            raise AssertionError(f"Decoded audit found sealed hits: {decoded}")
        if decoded["train_val_overlap_hits"] != 0:
            raise AssertionError(f"Decoded audit found val overlap: {decoded}")
        summary["decoded_audit"] = decoded
        summary["freshness_audit"] = manifest.get("freshness_audit", {})
        print(json.dumps(summary, indent=2))
        return

    manifest = repack_with_synth(args) if args.repack_only else build_stage2b_corpus(args)
    print(json.dumps(manifest.get("freshness_audit", {}), indent=2))


if __name__ == "__main__":
    main()

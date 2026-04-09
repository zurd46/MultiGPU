"""vLLM / MLX multi-GPU optimization module.

Supports:
- NVIDIA GPUs via vLLM (CUDA/NCCL)
- AMD GPUs via vLLM (ROCm)
- Apple Silicon via MLX-LM (Metal)
"""

from __future__ import annotations

import os
import re
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from .gpu_detect import GPUInfo, _run
from .platform_utils import IS_MACOS, IS_LINUX, IS_WINDOWS, IS_WSL


@dataclass
class VLLMConfig:
    """Optimal inference configuration based on detected GPUs.

    For NVIDIA/AMD: generates vLLM configuration.
    For Apple Silicon: generates MLX-LM configuration.
    """

    tensor_parallel_size: int = 1
    pipeline_parallel_size: int = 1
    gpu_memory_utilization: float = 0.90
    max_model_len: Optional[int] = None
    dtype: str = "auto"
    enforce_eager: bool = False
    enable_prefix_caching: bool = True
    swap_space_gb: int = 4
    block_size: int = 16
    max_num_batched_tokens: Optional[int] = None
    max_num_seqs: int = 256
    distributed_backend: str = "nccl"
    cuda_visible_devices: str = ""
    extra_env: dict[str, str] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    recommendations: list[str] = field(default_factory=list)
    # Apple Silicon / MLX specific
    backend: str = "vllm"  # "vllm" or "mlx"
    mlx_model_path: str = ""
    mlx_quantize: str = ""  # "", "4bit", "8bit"
    mlx_max_kv_size: Optional[int] = None
    mlx_trust_remote_code: bool = False

    def to_env_dict(self) -> dict[str, str]:
        """Return environment variables for the inference backend."""
        env = dict(self.extra_env)
        if self.backend == "mlx":
            # MLX uses Metal — no CUDA env vars needed
            env["MLX_USE_METAL"] = "1"
            return env

        if self.cuda_visible_devices:
            env["CUDA_VISIBLE_DEVICES"] = self.cuda_visible_devices
        env["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
        if self.tensor_parallel_size > 1:
            env["NCCL_P2P_DISABLE"] = "0"
            env["NCCL_IB_DISABLE"] = "1"
            env["NCCL_SOCKET_IFNAME"] = "lo"
        return env

    def to_cli_args(self) -> list[str]:
        """Return CLI arguments for the inference backend."""
        if self.backend == "mlx":
            return self._to_mlx_cli_args()
        return self._to_vllm_cli_args()

    def _to_vllm_cli_args(self) -> list[str]:
        """Return vLLM CLI arguments."""
        args = [
            f"--tensor-parallel-size={self.tensor_parallel_size}",
            f"--gpu-memory-utilization={self.gpu_memory_utilization}",
            f"--dtype={self.dtype}",
            f"--swap-space={self.swap_space_gb}",
            f"--block-size={self.block_size}",
            f"--max-num-seqs={self.max_num_seqs}",
        ]
        if self.pipeline_parallel_size > 1:
            args.append(f"--pipeline-parallel-size={self.pipeline_parallel_size}")
        if self.max_model_len:
            args.append(f"--max-model-len={self.max_model_len}")
        if self.enforce_eager:
            args.append("--enforce-eager")
        if self.enable_prefix_caching:
            args.append("--enable-prefix-caching")
        if self.max_num_batched_tokens:
            args.append(f"--max-num-batched-tokens={self.max_num_batched_tokens}")
        if self.distributed_backend:
            args.append(f"--distributed-executor-backend=ray")
        return args

    def _to_mlx_cli_args(self) -> list[str]:
        """Return MLX-LM server CLI arguments."""
        args = [
            f"--port={8000}",
        ]
        if self.max_model_len:
            args.append(f"--max-kv-size={self.max_model_len}")
        if self.mlx_trust_remote_code:
            args.append("--trust-remote-code")
        return args

    def to_launch_command(self, model: str, port: int = 8000) -> str:
        """Generate full launch command for the appropriate backend."""
        if self.backend == "mlx":
            return self._to_mlx_launch_command(model, port)
        return self._to_vllm_launch_command(model, port)

    def _to_vllm_launch_command(self, model: str, port: int = 8000) -> str:
        """Generate full vLLM launch command."""
        env_parts = []
        for k, v in self.to_env_dict().items():
            env_parts.append(f"{k}={v}")
        env_str = " ".join(env_parts)

        args_str = " \\\n    ".join(self._to_vllm_cli_args())

        cmd = f"""{env_str} \\
  python -m vllm.entrypoints.openai.api_server \\
    --model={model} \\
    --port={port} \\
    {args_str}"""
        return cmd

    def _to_mlx_launch_command(self, model: str, port: int = 8000) -> str:
        """Generate MLX-LM server launch command (OpenAI-compatible API)."""
        env_parts = [f"{k}={v}" for k, v in self.to_env_dict().items()]
        env_str = " ".join(env_parts) + " \\\n  " if env_parts else ""

        cmd = f"""{env_str}mlx_lm.server \\
    --model {model} \\
    --port {port}"""

        if self.max_model_len:
            cmd += f" \\\n    --max-kv-size {self.max_model_len}"

        if self.mlx_trust_remote_code:
            cmd += " \\\n    --trust-remote-code"

        return cmd

    def to_script(self, model: str, port: int = 8000) -> str:
        """Generate a complete launch script."""
        if self.backend == "mlx":
            return self._to_mlx_script(model, port)
        return self._to_vllm_script(model, port)

    def _to_vllm_script(self, model: str, port: int = 8000) -> str:
        """Generate a vLLM launch script."""
        env_lines = "\n".join(
            f"export {k}={v}" for k, v in self.to_env_dict().items()
        )
        args_str = " \\\n    ".join(self._to_vllm_cli_args())

        return f"""#!/bin/bash
# ============================================
# vLLM Launch Script - Generated by MultiGPU
# ============================================

# Environment variables
{env_lines}

# Launch vLLM
python -m vllm.entrypoints.openai.api_server \\
    --model={model} \\
    --port={port} \\
    {args_str}
"""

    def _to_mlx_script(self, model: str, port: int = 8000) -> str:
        """Generate an MLX-LM launch script."""
        env_lines = "\n".join(
            f"export {k}={v}" for k, v in self.to_env_dict().items()
        )

        extra_args = ""
        if self.max_model_len:
            extra_args += f" \\\n    --max-kv-size {self.max_model_len}"
        if self.mlx_trust_remote_code:
            extra_args += " \\\n    --trust-remote-code"

        return f"""#!/bin/bash
# ============================================
# MLX-LM Server Launch Script - Generated by MultiGPU
# Optimized for Apple Silicon ({self.extra_env.get('MULTIGPU_CHIP', 'Metal')})
# ============================================

# Environment variables
{env_lines}

# Check MLX-LM is installed
if ! python3 -c "import mlx_lm" 2>/dev/null; then
    echo "Installing MLX-LM..."
    pip3 install mlx-lm
fi

# Launch MLX-LM OpenAI-compatible server
mlx_lm.server \\
    --model {model} \\
    --port {port}{extra_args}
"""


def calculate_optimal_config(gpus: list[GPUInfo]) -> VLLMConfig:
    """Calculate optimal inference configuration for the given GPUs.

    Automatically selects the correct backend:
    - Apple Silicon → MLX-LM
    - NVIDIA → vLLM (CUDA)
    - AMD → vLLM (ROCm)
    """
    config = VLLMConfig()

    if not gpus:
        config.warnings.append("No GPUs detected!")
        return config

    # Check for Apple Silicon GPUs
    apple_gpus = [g for g in gpus if g.vendor == "Apple"]
    if apple_gpus:
        _configure_apple(config, apple_gpus)
        return config

    # Filter to compute-capable GPUs (NVIDIA for CUDA, AMD for ROCm)
    compute_gpus = [g for g in gpus if g.vendor in ("NVIDIA", "AMD")]

    if not compute_gpus:
        config.warnings.append("No NVIDIA, AMD, or Apple GPUs found for inference.")
        return config

    nvidia_gpus = [g for g in compute_gpus if g.vendor == "NVIDIA"]
    amd_gpus = [g for g in compute_gpus if g.vendor == "AMD"]

    # Determine primary GPU vendor
    if nvidia_gpus:
        _configure_nvidia(config, nvidia_gpus)
    elif amd_gpus:
        _configure_amd(config, amd_gpus)

    return config


def _configure_nvidia(config: VLLMConfig, gpus: list[GPUInfo]) -> None:
    """Configure vLLM for NVIDIA GPUs."""
    num_gpus = len(gpus)
    config.cuda_visible_devices = ",".join(str(g.index) for g in gpus)

    # Total VRAM calculation
    vram_per_gpu = [g.vram_mb for g in gpus if g.vram_mb]
    min_vram = min(vram_per_gpu) if vram_per_gpu else 0
    total_vram = sum(vram_per_gpu) if vram_per_gpu else 0

    # Tensor parallelism - use all GPUs if they have similar VRAM
    if num_gpus > 1:
        if vram_per_gpu:
            max_vram = max(vram_per_gpu)
            # GPUs should have similar VRAM for TP
            if min_vram >= max_vram * 0.8:
                config.tensor_parallel_size = num_gpus
                config.recommendations.append(
                    f"Using tensor parallelism across {num_gpus} GPUs (similar VRAM: {min_vram}-{max_vram} MB)"
                )
            else:
                # Mixed GPUs - use pipeline parallelism or just the matching ones
                config.warnings.append(
                    f"Mixed VRAM sizes detected ({min_vram}-{max_vram} MB). "
                    "Tensor parallelism works best with identical GPUs."
                )
                config.tensor_parallel_size = num_gpus
                config.gpu_memory_utilization = 0.85
                config.recommendations.append(
                    "Reduced memory utilization to 85% due to mixed GPU VRAM sizes"
                )
        else:
            config.tensor_parallel_size = num_gpus

    # Check NVLink availability
    has_nvlink = any(len(g.peer_gpus) > 0 for g in gpus)
    if num_gpus > 1 and has_nvlink:
        config.recommendations.append("NVLink detected - inter-GPU communication will be fast")
        config.extra_env["NCCL_P2P_LEVEL"] = "NVL"
    elif num_gpus > 1:
        config.recommendations.append(
            "No NVLink detected - using PCIe for inter-GPU communication"
        )
        config.extra_env["NCCL_P2P_DISABLE"] = "0"

    # Check PCIe bandwidth
    for gpu in gpus:
        if gpu.pcie_link_width and gpu.pcie_link_width != "x16":
            config.warnings.append(
                f"GPU {gpu.index} ({gpu.model}) running at PCIe {gpu.pcie_link_width} "
                f"(optimal: x16)"
            )

    # Memory utilization tuning
    if min_vram and min_vram >= 80000:  # 80GB+ (A100, H100)
        config.gpu_memory_utilization = 0.95
        config.max_num_seqs = 512
        config.recommendations.append("High-VRAM GPU detected - using 95% memory utilization")
    elif min_vram and min_vram >= 40000:  # 40GB+ (A6000, A100-40GB)
        config.gpu_memory_utilization = 0.92
        config.max_num_seqs = 256
    elif min_vram and min_vram >= 20000:  # 20GB+ (3090, 4090)
        config.gpu_memory_utilization = 0.90
        config.max_num_seqs = 128
    elif min_vram:
        config.gpu_memory_utilization = 0.85
        config.max_num_seqs = 64
        config.recommendations.append(
            f"Limited VRAM ({min_vram} MB) - consider smaller models or quantization"
        )

    # Compute capability checks
    for gpu in gpus:
        if gpu.compute_capability:
            try:
                cc = float(gpu.compute_capability)
                if cc >= 8.0:
                    config.dtype = "bfloat16"
                    config.recommendations.append(
                        f"GPU {gpu.index} supports bfloat16 (compute capability {cc})"
                    )
                elif cc >= 7.0:
                    config.dtype = "float16"
                else:
                    config.warnings.append(
                        f"GPU {gpu.index} has compute capability {cc} - "
                        "may have limited vLLM support"
                    )
            except ValueError:
                pass

    # Max model length estimation based on total VRAM
    if total_vram:
        if total_vram >= 160000:
            config.max_model_len = 32768
        elif total_vram >= 80000:
            config.max_model_len = 16384
        elif total_vram >= 48000:
            config.max_model_len = 8192
        elif total_vram >= 24000:
            config.max_model_len = 4096
        else:
            config.max_model_len = 2048
        config.recommendations.append(
            f"Suggested max context length: {config.max_model_len} tokens "
            f"(based on {total_vram // 1024} GB total VRAM)"
        )

    # NUMA awareness
    numa_nodes = set(g.numa_node for g in gpus if g.numa_node is not None)
    if len(numa_nodes) > 1:
        config.warnings.append(
            f"GPUs are on different NUMA nodes ({numa_nodes}). "
            "Consider NUMA-aware process pinning for best performance."
        )
        config.extra_env["NCCL_SOCKET_IFNAME"] = "lo"

    # General recommendations
    config.recommendations.append("Enable persistence mode: sudo nvidia-smi -pm 1")
    config.recommendations.append("Set GPU clocks to max: sudo nvidia-smi -ac <mem_clock>,<gpu_clock>")


def _configure_amd(config: VLLMConfig, gpus: list[GPUInfo]) -> None:
    """Configure vLLM for AMD GPUs (ROCm)."""
    num_gpus = len(gpus)

    if num_gpus > 1:
        config.tensor_parallel_size = num_gpus

    config.extra_env["HIP_VISIBLE_DEVICES"] = ",".join(str(g.index) for g in gpus)
    config.extra_env["VLLM_USE_ROCM"] = "1"
    config.dtype = "float16"

    config.recommendations.append("Ensure ROCm is installed: sudo apt install rocm-dkms rocm-libs")
    config.recommendations.append("Verify ROCm: rocm-smi")

    vram_per_gpu = [g.vram_mb for g in gpus if g.vram_mb]
    if vram_per_gpu:
        min_vram = min(vram_per_gpu)
        if min_vram >= 60000:
            config.gpu_memory_utilization = 0.92
        elif min_vram >= 16000:
            config.gpu_memory_utilization = 0.88
        else:
            config.gpu_memory_utilization = 0.82


def _configure_apple(config: VLLMConfig, gpus: list[GPUInfo]) -> None:
    """Configure MLX-LM inference for Apple Silicon GPUs."""
    config.backend = "mlx"
    config.distributed_backend = ""

    gpu = gpus[0]  # Apple Silicon has a single integrated GPU
    chip = gpu.chip_name or "Apple Silicon"
    config.extra_env["MULTIGPU_CHIP"] = chip

    total_mem = gpu.vram_mb or 0  # Unified memory total

    # MLX uses unified memory — estimate usable GPU memory
    # macOS typically reserves ~2-4 GB for system, rest is available
    if total_mem >= 192 * 1024:  # 192 GB (Ultra)
        usable_pct = 0.90
        config.max_num_seqs = 256
        config.max_model_len = 32768
    elif total_mem >= 96 * 1024:  # 96 GB (Max)
        usable_pct = 0.88
        config.max_num_seqs = 128
        config.max_model_len = 16384
    elif total_mem >= 48 * 1024:  # 48 GB (Max)
        usable_pct = 0.85
        config.max_num_seqs = 64
        config.max_model_len = 8192
    elif total_mem >= 32 * 1024:  # 32 GB (Pro)
        usable_pct = 0.80
        config.max_num_seqs = 32
        config.max_model_len = 4096
    elif total_mem >= 16 * 1024:  # 16 GB (base)
        usable_pct = 0.75
        config.max_num_seqs = 16
        config.max_model_len = 2048
    else:
        usable_pct = 0.70
        config.max_num_seqs = 8
        config.max_model_len = 1024

    config.gpu_memory_utilization = usable_pct
    config.dtype = "float16"  # MLX default, bfloat16 also supported on M3+

    # Detect M3+ for bfloat16 support
    chip_lower = chip.lower()
    if any(f"m{gen}" in chip_lower for gen in ["3", "4", "5", "6"]):
        config.dtype = "bfloat16"
        config.recommendations.append(
            f"{chip} supports bfloat16 via Metal — using bfloat16 for better quality"
        )
    else:
        config.recommendations.append(
            f"{chip} using float16 (bfloat16 available on M3+)"
        )

    # GPU core count info
    if gpu.gpu_core_count:
        config.recommendations.append(
            f"{chip}: {gpu.gpu_core_count}-core GPU, "
            f"{gpu.neural_engine_cores}-core Neural Engine"
        )

    # Memory recommendations
    usable_gb = int(total_mem * usable_pct / 1024)
    config.recommendations.append(
        f"Unified memory: {total_mem // 1024} GB total, ~{usable_gb} GB usable for inference"
    )

    if config.max_model_len:
        config.recommendations.append(
            f"Suggested max context length: {config.max_model_len} tokens"
        )

    # MLX-specific recommendations
    config.recommendations.append(
        "MLX-LM provides an OpenAI-compatible API at /v1/chat/completions"
    )
    config.recommendations.append(
        "Install/upgrade: pip install -U mlx mlx-lm"
    )

    # Quantization recommendation based on memory
    if total_mem < 32 * 1024:
        config.mlx_quantize = "4bit"
        config.recommendations.append(
            "Recommended: use 4-bit quantized models (e.g. mlx-community/*-4bit) "
            "to fit larger models in memory"
        )
    elif total_mem < 64 * 1024:
        config.mlx_quantize = "8bit"
        config.recommendations.append(
            "8-bit quantized models recommended for best quality/memory tradeoff"
        )


def apply_system_optimizations(gpus: list[GPUInfo]) -> list[tuple[str, bool, str]]:
    """Apply system-level optimizations for inference.

    Returns list of (optimization_name, success, message).
    """
    results: list[tuple[str, bool, str]] = []

    # macOS / Apple Silicon optimizations
    apple_gpus = [g for g in gpus if g.vendor == "Apple"]
    if apple_gpus:
        return _apply_macos_optimizations(apple_gpus)

    # Windows optimizations
    if IS_WINDOWS:
        return _apply_windows_optimizations(gpus)

    nvidia_gpus = [g for g in gpus if g.vendor == "NVIDIA"]

    if nvidia_gpus:
        # Enable persistence mode
        out = _run(["sudo", "nvidia-smi", "-pm", "1"])
        success = "Enabled" in out
        results.append(("NVIDIA Persistence Mode", success, out or "Failed"))

        # Set compute mode to DEFAULT (allow multiple contexts)
        out = _run(["sudo", "nvidia-smi", "-c", "0"])
        success = bool(out) and "error" not in out.lower()
        results.append(("NVIDIA Compute Mode (Default)", success, out or "Failed"))

        # Disable ECC if user wants max VRAM (optional, we just report status)
        out = _run(["nvidia-smi", "--query-gpu=ecc.mode.current", "--format=csv,noheader"])
        if out and "Enabled" in out:
            results.append((
                "ECC Memory",
                True,
                "ECC is enabled (reduces usable VRAM by ~6%). "
                "Disable with: sudo nvidia-smi -e 0 (requires reboot)",
            ))

    # Linux/WSL system-level optimizations
    # Disable CPU frequency scaling
    gov_path = Path("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor")
    if gov_path.exists():
        try:
            current = gov_path.read_text().strip()
            if current != "performance":
                _run(["sudo", "bash", "-c",
                      "echo performance | tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor"])
                results.append(("CPU Governor → performance", True, f"Changed from {current}"))
            else:
                results.append(("CPU Governor", True, "Already set to performance"))
        except OSError:
            results.append(("CPU Governor", False, "Could not read/set"))

    # Huge pages
    hp_path = Path("/sys/kernel/mm/transparent_hugepage/enabled")
    if hp_path.exists():
        try:
            current = hp_path.read_text().strip()
            results.append(("Transparent Hugepages", True, f"Current: {current}"))
        except OSError:
            pass

    # Check IOMMU
    if not IS_WSL:
        iommu = _run(["bash", "-c", "dmesg | grep -i iommu | head -3"])
        if iommu:
            results.append(("IOMMU", True, "IOMMU detected in system"))

    # WSL-specific notes
    if IS_WSL:
        results.append(("WSL Mode", True, "Running under WSL — GPU via CUDA on WSL"))
        # Check WSL GPU support
        nvidia_out = _run(["nvidia-smi"])
        if nvidia_out:
            results.append(("WSL CUDA", True, "NVIDIA GPU accessible via WSL"))
        else:
            results.append(("WSL CUDA", False, "No NVIDIA GPU detected in WSL"))

    return results


def _apply_windows_optimizations(gpus: list[GPUInfo]) -> list[tuple[str, bool, str]]:
    """Apply Windows-specific optimizations for GPU inference."""
    results: list[tuple[str, bool, str]] = []

    nvidia_gpus = [g for g in gpus if g.vendor == "NVIDIA"]

    # Check NVIDIA driver
    if nvidia_gpus:
        out = _run(["nvidia-smi"])
        if out:
            results.append(("NVIDIA Driver", True, "NVIDIA driver detected and working"))
            # Persistence mode is usually on by default on Windows
            results.append(("Persistence Mode", True, "Managed by Windows driver"))
        else:
            results.append(("NVIDIA Driver", False, "nvidia-smi not found — install NVIDIA drivers"))

    # Check Windows power plan
    power_out = _run(["powershell", "-NoProfile", "-Command",
                      "(Get-CimInstance -ClassName Win32_OperatingSystem).PowerManagementCapabilities"])
    power_plan = _run(["powershell", "-NoProfile", "-Command",
                       "powercfg /getactivescheme"])
    if "High performance" in power_plan or "Ultimate" in power_plan:
        results.append(("Power Plan", True, f"Active: {power_plan.split(':')[-1].strip() if ':' in power_plan else 'OK'}"))
    else:
        results.append(("Power Plan", False,
                        "Set to 'High performance' for best inference: "
                        "powercfg /setactive 8c5e7fda-e8bf-4a96-9a85-a6e23a8c635c"))

    # Check Windows version for WSL2
    win_ver = _run(["powershell", "-NoProfile", "-Command",
                    "[System.Environment]::OSVersion.Version.ToString()"])
    results.append(("Windows Version", True, f"Windows {win_ver}"))

    # Check Docker Desktop
    docker_out = _run(["docker", "--version"])
    if docker_out:
        results.append(("Docker", True, f"{docker_out} installed"))
    else:
        results.append(("Docker", False, "Install Docker Desktop for containerized inference"))

    # Check Python
    python_out = _run(["python", "--version"])
    python3_out = _run(["python3", "--version"])
    py_ver = python_out or python3_out
    if py_ver:
        results.append(("Python", True, py_ver))
    else:
        results.append(("Python", False, "Python not found"))

    return results


def _apply_macos_optimizations(gpus: list[GPUInfo]) -> list[tuple[str, bool, str]]:
    """Apply macOS-specific optimizations for Apple Silicon inference."""
    results: list[tuple[str, bool, str]] = []

    gpu = gpus[0] if gpus else None
    chip = gpu.chip_name if gpu else "Apple Silicon"

    # Check MLX installation
    try:
        import importlib
        mlx_spec = importlib.util.find_spec("mlx")
        if mlx_spec:
            results.append(("MLX Framework", True, "MLX is installed"))
        else:
            results.append(("MLX Framework", False, "MLX not installed — run: pip install mlx mlx-lm"))
    except (ImportError, ModuleNotFoundError):
        results.append(("MLX Framework", False, "MLX not installed — run: pip install mlx mlx-lm"))

    # Check MLX-LM
    try:
        import importlib
        mlx_lm_spec = importlib.util.find_spec("mlx_lm")
        if mlx_lm_spec:
            results.append(("MLX-LM Server", True, "MLX-LM is installed (OpenAI-compatible API)"))
        else:
            results.append(("MLX-LM Server", False, "MLX-LM not installed — run: pip install mlx-lm"))
    except (ImportError, ModuleNotFoundError):
        results.append(("MLX-LM Server", False, "MLX-LM not installed — run: pip install mlx-lm"))

    # Check memory pressure
    vm_out = _run(["vm_stat"])
    if vm_out:
        # Parse vm_stat for memory pressure
        free_match = re.search(r"Pages free:\s+(\d+)", vm_out)
        if free_match:
            free_pages = int(free_match.group(1))
            free_mb = free_pages * 16384 // (1024 * 1024)  # page size ~16KB on ARM
            if free_mb > 4096:
                results.append(("Memory Pressure", True, f"~{free_mb // 1024} GB free — good for inference"))
            else:
                results.append(("Memory Pressure", False,
                                f"Low free memory (~{free_mb // 1024} GB). Close other apps for better performance"))

    # Check swap usage
    swap_out = _run(["sysctl", "-n", "vm.swapusage"])
    if swap_out and "used" in swap_out:
        used_match = re.search(r"used\s*=\s*([\d.]+)M", swap_out)
        if used_match:
            swap_used = float(used_match.group(1))
            if swap_used > 1024:
                results.append(("Swap Usage", False,
                                f"{swap_used / 1024:.1f} GB swap used — model may be too large for memory"))
            else:
                results.append(("Swap Usage", True, f"{swap_used:.0f} MB swap used — OK"))

    # macOS power mode
    results.append(("Power Mode", True,
                     "For best performance: System Settings → Battery → High Power Mode"))

    # Spotlight indexing (can interfere with large model loading)
    results.append(("Tip: Spotlight", True,
                     "Disable Spotlight for model dirs: mdutil -i off <path>"))

    return results


def get_model_size_recommendation(total_vram_mb: int, backend: str = "vllm") -> list[dict[str, str]]:
    """Suggest models that fit the available VRAM/memory."""
    if backend == "mlx":
        return _get_mlx_model_recommendations(total_vram_mb)
    return _get_vllm_model_recommendations(total_vram_mb)


def _get_vllm_model_recommendations(total_vram_mb: int) -> list[dict[str, str]]:
    """Suggest models for vLLM (NVIDIA/AMD)."""
    models = []
    vram_gb = total_vram_mb / 1024

    if vram_gb >= 160:
        models.append({"name": "Llama 3.1 405B (AWQ/GPTQ)", "size": "~110 GB", "quant": "4-bit"})
        models.append({"name": "Llama 3.1 70B", "size": "~140 GB", "quant": "FP16"})
    if vram_gb >= 80:
        models.append({"name": "Llama 3.1 70B (AWQ/GPTQ)", "size": "~38 GB", "quant": "4-bit"})
        models.append({"name": "Mixtral 8x22B", "size": "~80 GB", "quant": "FP16"})
    if vram_gb >= 48:
        models.append({"name": "Llama 3.1 70B (AWQ)", "size": "~38 GB", "quant": "4-bit"})
        models.append({"name": "CodeLlama 34B", "size": "~34 GB", "quant": "FP16"})
    if vram_gb >= 24:
        models.append({"name": "Llama 3.1 8B", "size": "~16 GB", "quant": "FP16"})
        models.append({"name": "Mistral 7B", "size": "~14 GB", "quant": "FP16"})
        models.append({"name": "Mixtral 8x7B (AWQ)", "size": "~24 GB", "quant": "4-bit"})
    if vram_gb >= 12:
        models.append({"name": "Llama 3.1 8B (AWQ)", "size": "~5 GB", "quant": "4-bit"})
        models.append({"name": "Phi-3 Mini", "size": "~8 GB", "quant": "FP16"})
    if vram_gb >= 8:
        models.append({"name": "TinyLlama 1.1B", "size": "~2 GB", "quant": "FP16"})
        models.append({"name": "Phi-2", "size": "~6 GB", "quant": "FP16"})

    return models


def _get_mlx_model_recommendations(total_mem_mb: int) -> list[dict[str, str]]:
    """Suggest MLX-compatible models for Apple Silicon.

    Uses mlx-community HuggingFace models optimized for MLX.
    """
    models = []
    mem_gb = total_mem_mb / 1024

    if mem_gb >= 192:
        models.append({"name": "mlx-community/Llama-3.1-405B-Instruct-4bit", "size": "~110 GB", "quant": "4-bit MLX"})
        models.append({"name": "mlx-community/Llama-3.1-70B-Instruct-bf16", "size": "~140 GB", "quant": "BF16 MLX"})
    if mem_gb >= 96:
        models.append({"name": "mlx-community/Llama-3.1-70B-Instruct-4bit", "size": "~38 GB", "quant": "4-bit MLX"})
        models.append({"name": "mlx-community/Qwen2.5-72B-Instruct-4bit", "size": "~40 GB", "quant": "4-bit MLX"})
    if mem_gb >= 64:
        models.append({"name": "mlx-community/Llama-3.1-70B-Instruct-8bit", "size": "~70 GB", "quant": "8-bit MLX"})
        models.append({"name": "mlx-community/Mixtral-8x7B-Instruct-v0.1-bf16", "size": "~47 GB", "quant": "BF16 MLX"})
    if mem_gb >= 32:
        models.append({"name": "mlx-community/Qwen2.5-32B-Instruct-4bit", "size": "~18 GB", "quant": "4-bit MLX"})
        models.append({"name": "mlx-community/Mixtral-8x7B-Instruct-v0.1-4bit", "size": "~24 GB", "quant": "4-bit MLX"})
        models.append({"name": "mlx-community/Llama-3.1-8B-Instruct-bf16", "size": "~16 GB", "quant": "BF16 MLX"})
    if mem_gb >= 16:
        models.append({"name": "mlx-community/Llama-3.1-8B-Instruct-4bit", "size": "~5 GB", "quant": "4-bit MLX"})
        models.append({"name": "mlx-community/Mistral-7B-Instruct-v0.3-4bit", "size": "~4 GB", "quant": "4-bit MLX"})
        models.append({"name": "mlx-community/Qwen2.5-7B-Instruct-4bit", "size": "~4 GB", "quant": "4-bit MLX"})
        models.append({"name": "mlx-community/Phi-3.5-mini-instruct-4bit", "size": "~2 GB", "quant": "4-bit MLX"})
    if mem_gb >= 8:
        models.append({"name": "mlx-community/Llama-3.2-3B-Instruct-4bit", "size": "~2 GB", "quant": "4-bit MLX"})
        models.append({"name": "mlx-community/Phi-3.5-mini-instruct-4bit", "size": "~2 GB", "quant": "4-bit MLX"})
        models.append({"name": "mlx-community/SmolLM2-1.7B-Instruct-4bit", "size": "~1 GB", "quant": "4-bit MLX"})

    return models

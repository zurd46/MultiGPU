"""Cross-platform utility module — centralized platform detection and helpers.

Supports: Linux, macOS (Apple Silicon/Intel), Windows (native + WSL).
"""

from __future__ import annotations

import os
import platform
import shutil
import subprocess
from typing import Optional


# ──────────────────────────────────────────────
# Platform Detection
# ──────────────────────────────────────────────

SYSTEM = platform.system()  # "Linux", "Darwin", "Windows"
IS_MACOS = SYSTEM == "Darwin"
IS_LINUX = SYSTEM == "Linux"
IS_WINDOWS = SYSTEM == "Windows"

# WSL detection
IS_WSL = False
WSL_DISTRO = ""
if IS_LINUX:
    try:
        with open("/proc/version", "r") as f:
            _proc_version = f.read().lower()
        IS_WSL = "microsoft" in _proc_version or "wsl" in _proc_version
        if IS_WSL:
            _wsld = os.environ.get("WSL_DISTRO_NAME", "")
            if _wsld:
                WSL_DISTRO = _wsld
    except (OSError, FileNotFoundError):
        pass

# Architecture
ARCH = platform.machine()  # "arm64", "x86_64", "AMD64"
IS_ARM64 = ARCH in ("arm64", "aarch64")
IS_X86 = ARCH in ("x86_64", "AMD64", "x86")

# Apple Silicon
IS_APPLE_SILICON = IS_MACOS and IS_ARM64


def get_platform_name() -> str:
    """Return a human-readable platform name."""
    if IS_APPLE_SILICON:
        chip = _get_apple_chip_name()
        return f"macOS ({chip})" if chip else "macOS (Apple Silicon)"
    if IS_MACOS:
        return f"macOS ({ARCH})"
    if IS_WSL:
        distro = WSL_DISTRO or "WSL"
        return f"Windows Subsystem for Linux ({distro})"
    if IS_LINUX:
        return f"Linux ({ARCH})"
    if IS_WINDOWS:
        return f"Windows ({ARCH})"
    return f"Unknown ({SYSTEM}/{ARCH})"


def get_platform_tag() -> str:
    """Return a short platform tag for backend selection."""
    if IS_APPLE_SILICON:
        return "macos-apple"
    if IS_MACOS:
        return "macos-intel"
    if IS_WSL:
        return "wsl"
    if IS_LINUX:
        return "linux"
    if IS_WINDOWS:
        return "windows"
    return "unknown"


def _get_apple_chip_name() -> str:
    """Get Apple chip name on macOS."""
    if not IS_MACOS:
        return ""
    try:
        result = subprocess.run(
            ["sysctl", "-n", "machdep.cpu.brand_string"],
            capture_output=True, text=True, timeout=5,
        )
        if result.returncode == 0:
            chip = result.stdout.strip()
            if chip.startswith("Apple "):
                return chip
            return chip
    except (subprocess.SubprocessError, FileNotFoundError):
        pass
    return ""


# ──────────────────────────────────────────────
# Cross-platform process management
# ──────────────────────────────────────────────

def kill_process_by_name(name: str) -> bool:
    """Kill a process by name, cross-platform.

    On Linux/macOS: uses pkill
    On Windows: uses taskkill
    """
    if IS_WINDOWS:
        result = subprocess.run(
            ["taskkill", "/F", "/IM", name],
            capture_output=True, text=True, timeout=10,
        )
        return result.returncode == 0
    else:
        result = subprocess.run(
            ["pkill", "-f", name],
            capture_output=True, text=True, timeout=10,
        )
        return result.returncode == 0


def kill_process_by_pattern(pattern: str) -> bool:
    """Kill processes matching a pattern, cross-platform."""
    if IS_WINDOWS:
        # Find PIDs matching pattern, then kill them
        try:
            result = subprocess.run(
                ["wmic", "process", "where",
                 f"commandline like '%{pattern}%'", "call", "terminate"],
                capture_output=True, text=True, timeout=15,
            )
            return result.returncode == 0
        except (subprocess.SubprocessError, FileNotFoundError):
            return False
    else:
        result = subprocess.run(
            ["pkill", "-f", pattern],
            capture_output=True, text=True, timeout=10,
        )
        return result.returncode == 0


def find_processes(pattern: str) -> list[str]:
    """Find PIDs of processes matching a pattern."""
    pids = []
    if IS_WINDOWS:
        try:
            result = subprocess.run(
                ["wmic", "process", "where",
                 f"commandline like '%{pattern}%'", "get", "processid"],
                capture_output=True, text=True, timeout=15,
            )
            if result.returncode == 0:
                for line in result.stdout.strip().splitlines():
                    line = line.strip()
                    if line.isdigit():
                        pids.append(line)
        except (subprocess.SubprocessError, FileNotFoundError):
            pass
    else:
        try:
            result = subprocess.run(
                ["pgrep", "-f", pattern],
                capture_output=True, text=True, timeout=10,
            )
            if result.returncode == 0 and result.stdout.strip():
                pids = result.stdout.strip().splitlines()
        except (subprocess.SubprocessError, FileNotFoundError):
            pass
    return pids


def run_command(cmd: list[str], timeout: int = 15) -> str:
    """Run a command and return stdout, empty string on failure."""
    try:
        result = subprocess.run(
            cmd, capture_output=True, text=True, timeout=timeout,
        )
        return result.stdout.strip()
    except (subprocess.SubprocessError, FileNotFoundError):
        return ""


def which(name: str) -> str:
    """Find the full path of an executable, cross-platform."""
    return shutil.which(name) or ""


# ──────────────────────────────────────────────
# Package management helpers
# ──────────────────────────────────────────────

def get_python_package_version(package: str) -> str:
    """Get the installed version of a Python package."""
    out = run_command(["python3", "-m", "pip", "show", package])
    if not out:
        out = run_command(["python", "-m", "pip", "show", package])
    if out:
        for line in out.splitlines():
            if line.startswith("Version:"):
                return line.split(":", 1)[1].strip()
    return ""


def has_command(name: str) -> bool:
    """Check if a CLI command is available."""
    return bool(shutil.which(name))


# ──────────────────────────────────────────────
# Platform-specific feature support
# ──────────────────────────────────────────────

def supports_docker_gpu() -> bool:
    """Check if Docker GPU passthrough is available on this platform."""
    if IS_MACOS:
        return False  # Docker on macOS has no GPU passthrough
    if IS_WSL:
        # WSL2 supports GPU passthrough via Docker Desktop + CUDA
        return has_command("nvidia-smi") and has_command("docker")
    if IS_LINUX:
        return has_command("docker")
    if IS_WINDOWS:
        # Docker Desktop for Windows with WSL2 backend
        return has_command("docker")
    return False


def supports_vllm() -> bool:
    """Check if vLLM is supported on this platform."""
    if IS_MACOS:
        return False  # vLLM requires CUDA/ROCm
    # vLLM works on Linux, WSL (with CUDA), and potentially Windows
    return True


def supports_mlx() -> bool:
    """Check if MLX is supported on this platform."""
    return IS_APPLE_SILICON


def default_inference_backend() -> str:
    """Return the default inference backend for this platform."""
    if IS_APPLE_SILICON:
        return "mlx"
    return "vllm"
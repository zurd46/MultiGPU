"""Driver installation module - handles NVIDIA, AMD, Intel, and Apple GPU drivers.

Key design principle for mixed GPUs:
NVIDIA uses ONE unified kernel driver for ALL GPUs. But different GPU architectures
require a MINIMUM driver version. When you have e.g. an RTX 3090 (Ampere) and an
RTX 5060 Ti (Blackwell), the driver MUST be new enough to support the newest
architecture. This module computes the correct driver version for ALL installed GPUs.

For Apple Silicon: drivers are built into macOS (Metal). This module checks for
MLX framework availability and manages MLX-related packages.
"""

from __future__ import annotations

import platform
import re
import subprocess
from dataclasses import dataclass, field
from typing import Optional

from .gpu_detect import GPUInfo, _run
from .platform_utils import IS_MACOS, IS_LINUX, IS_WINDOWS, IS_WSL


# ──────────────────────────────────────────────────────────
# NVIDIA architecture → minimum driver version mapping
# This ensures mixed-GPU setups get a driver that works for ALL cards
# ──────────────────────────────────────────────────────────
NVIDIA_ARCH_MIN_DRIVER: dict[str, int] = {
    # Architecture name → minimum driver branch (major version)
    "blackwell":   570,   # RTX 5090, 5080, 5070 Ti, 5060 Ti (GB2xx)
    "ada":         525,   # RTX 4090, 4080, 4070, 4060 (AD1xx)
    "hopper":      525,   # H100, H200 (GH1xx)
    "ampere":      470,   # RTX 3090, 3080, 3070, 3060, A100 (GA1xx)
    "turing":      418,   # RTX 2080, 2070, 2060, T4 (TU1xx)
    "volta":       384,   # V100, Titan V (GV1xx)
    "pascal":      390,   # GTX 1080, 1070, 1060, P100 (GP1xx)
    "maxwell":     390,   # GTX 980, 970, 960 (GM2xx)
    "kepler":      390,   # GTX 780, 770, K80 (GK1xx) - EOL in newer drivers
}

# PCI device ID prefix → architecture mapping (first 2 hex chars of device_id)
# This maps the actual hardware IDs to architecture names
NVIDIA_DEVICE_ARCH: dict[str, str] = {
    # Blackwell (GB2xx) - 2Bxx / 2Cxx range
    "2b": "blackwell", "2c": "blackwell", "2d": "blackwell",
    # Ada Lovelace (AD1xx) - 26xx / 27xx range
    "26": "ada", "27": "ada", "28": "ada",
    # Hopper (GH1xx) - 23xx range
    "23": "hopper",
    # Ampere (GA1xx) - 20xx / 22xx / 25xx range
    "20": "ampere", "22": "ampere", "25": "ampere",
    # Turing (TU1xx) - 1exx / 1fxx / 21xx range
    "1e": "turing", "1f": "turing", "21": "turing",
    # Volta (GV1xx) - 1dxx range
    "1d": "volta",
    # Pascal (GP1xx) - 15xx / 17xx / 1bxx / 1cxx range
    "15": "pascal", "17": "pascal", "1b": "pascal", "1c": "pascal",
    # Maxwell (GM2xx) - 13xx / 14xx range
    "13": "maxwell", "14": "maxwell",
    # Kepler (GK1xx) - 0fxx / 10xx / 11xx / 12xx range
    "0f": "kepler", "10": "kepler", "11": "kepler", "12": "kepler",
}


@dataclass
class DriverOption:
    """A driver option that can be installed."""

    package: str
    version: str
    vendor: str
    is_recommended: bool
    is_installed: bool
    source: str  # "ubuntu", "ppa", "runfile", "package"


@dataclass
class MixedGPUAnalysis:
    """Analysis of mixed-GPU driver compatibility."""

    gpus: list[GPUInfo]
    architectures: dict[int, str]  # gpu_index → architecture name
    min_driver_needed: int  # minimum driver branch for ALL GPUs
    newest_arch: str  # the newest architecture present
    oldest_arch: str  # the oldest architecture present
    is_mixed: bool  # True if different architectures are present
    compatible: bool  # True if a single driver can support all GPUs
    warnings: list[str] = field(default_factory=list)
    info: list[str] = field(default_factory=list)


def _apt_installed(package: str) -> bool:
    """Check if a package is installed via dpkg."""
    out = _run(["dpkg", "-s", package])
    return "Status: install ok installed" in out


def _get_current_nvidia_driver() -> str:
    """Get currently loaded NVIDIA driver version."""
    out = _run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"])
    if out:
        return out.strip().splitlines()[0].strip()
    # Fallback: check modinfo
    out = _run(["modinfo", "nvidia"])
    for line in out.splitlines():
        if line.startswith("version:"):
            return line.split(":", 1)[1].strip()
    return ""


def _get_driver_branch(version_str: str) -> int:
    """Extract the major driver branch number from a version string like '550.120'."""
    match = re.match(r"(\d+)", version_str)
    return int(match.group(1)) if match else 0


def detect_nvidia_architecture(gpu: GPUInfo) -> str:
    """Detect the NVIDIA GPU architecture from its PCI device ID."""
    if not gpu.device_id or len(gpu.device_id) < 2:
        return "unknown"

    prefix = gpu.device_id[:2].lower()
    arch = NVIDIA_DEVICE_ARCH.get(prefix, "")

    if arch:
        return arch

    # Fallback: try to detect from model name
    model_lower = gpu.model.lower()
    if any(x in model_lower for x in ["5090", "5080", "5070", "5060", "gb2"]):
        return "blackwell"
    if any(x in model_lower for x in ["4090", "4080", "4070", "4060", "ad1", "l40", "l4 "]):
        return "ada"
    if any(x in model_lower for x in ["h100", "h200", "h800", "gh1", "gh2"]):
        return "hopper"
    if any(x in model_lower for x in ["3090", "3080", "3070", "3060", "a100", "a6000", "a5000", "a4000", "a40", "a30", "a10", "a16"]):
        return "ampere"
    if any(x in model_lower for x in ["2080", "2070", "2060", "1660", "t4 ", "tu1"]):
        return "turing"
    if any(x in model_lower for x in ["v100", "titan v"]):
        return "volta"
    if any(x in model_lower for x in ["1080", "1070", "1060", "1050", "1030", "p100", "p40", "p4 "]):
        return "pascal"
    if any(x in model_lower for x in ["980", "970", "960", "950", "m40", "m60"]):
        return "maxwell"
    if any(x in model_lower for x in ["780", "770", "760", "750", "k80", "k40", "k20"]):
        return "kepler"

    # Check compute capability if available
    if gpu.compute_capability:
        try:
            cc = float(gpu.compute_capability)
            if cc >= 10.0:
                return "blackwell"
            elif cc >= 8.9:
                return "ada"
            elif cc >= 9.0:
                return "hopper"
            elif cc >= 8.0:
                return "ampere"
            elif cc >= 7.5:
                return "turing"
            elif cc >= 7.0:
                return "volta"
            elif cc >= 6.0:
                return "pascal"
            elif cc >= 5.0:
                return "maxwell"
            elif cc >= 3.0:
                return "kepler"
        except ValueError:
            pass

    return "unknown"


def analyze_mixed_gpus(gpus: list[GPUInfo]) -> MixedGPUAnalysis:
    """Analyze mixed NVIDIA GPU configurations and determine driver compatibility.

    When you have GPUs from different generations (e.g., RTX 3090 + RTX 5060 Ti),
    this function determines:
    1. What architecture each GPU is
    2. What's the minimum driver version that supports ALL GPUs
    3. Whether there are any compatibility concerns
    """
    nvidia_gpus = [g for g in gpus if g.vendor == "NVIDIA"]

    architectures: dict[int, str] = {}
    arch_set: set[str] = set()

    for gpu in nvidia_gpus:
        arch = detect_nvidia_architecture(gpu)
        architectures[gpu.index] = arch
        if arch != "unknown":
            arch_set.add(arch)

    # Determine minimum driver version needed for ALL GPUs
    min_driver = 0
    newest_arch = "unknown"
    oldest_arch = "unknown"

    arch_order = list(NVIDIA_ARCH_MIN_DRIVER.keys())  # ordered newest to oldest

    for arch in arch_set:
        min_ver = NVIDIA_ARCH_MIN_DRIVER.get(arch, 0)
        if min_ver > min_driver:
            min_driver = min_ver

    # Find newest and oldest architectures
    for arch in arch_order:
        if arch in arch_set:
            newest_arch = arch
            break
    for arch in reversed(arch_order):
        if arch in arch_set:
            oldest_arch = arch
            break

    is_mixed = len(arch_set) > 1
    compatible = True
    warnings: list[str] = []
    info: list[str] = []

    if is_mixed:
        info.append(f"Mixed GPU architectures detected: {', '.join(sorted(arch_set))}")
        info.append(f"Minimum driver branch needed: {min_driver}+ (required by {newest_arch})")

        # Check if oldest architecture is still supported in newest driver
        if "kepler" in arch_set and min_driver >= 535:
            warnings.append(
                "Kepler GPUs (GTX 7xx, K-series) are NOT supported in driver 535+. "
                "They were dropped after driver 470. You cannot run Kepler + modern GPUs "
                "with a single driver. Consider removing the Kepler GPU."
            )
            compatible = False

        if "maxwell" in arch_set and ("blackwell" in arch_set or "ada" in arch_set):
            warnings.append(
                "Maxwell GPUs (GTX 9xx) have limited support in very new drivers. "
                "Verify that driver {min_driver}+ still supports your Maxwell GPU."
            )

        # Performance warning for mixed setups
        if is_mixed:
            warnings.append(
                f"Mixed architectures ({oldest_arch} + {newest_arch}): "
                "vLLM tensor parallelism will be limited by the slowest GPU. "
                "Consider using pipeline parallelism or running separate instances."
            )

    # Per-GPU info
    for gpu in nvidia_gpus:
        arch = architectures.get(gpu.index, "unknown")
        min_ver = NVIDIA_ARCH_MIN_DRIVER.get(arch, 0)
        info.append(f"GPU {gpu.index} ({gpu.model}): {arch} architecture, needs driver {min_ver}+")

    # Check current driver compatibility
    current = _get_current_nvidia_driver()
    if current:
        current_branch = _get_driver_branch(current)
        if current_branch < min_driver:
            warnings.append(
                f"Current driver {current} (branch {current_branch}) is TOO OLD for {newest_arch} GPUs. "
                f"Need driver branch {min_driver}+. Run: multigpu drivers install --auto"
            )
        else:
            info.append(f"Current driver {current} (branch {current_branch}) supports all detected GPUs")

    return MixedGPUAnalysis(
        gpus=nvidia_gpus,
        architectures=architectures,
        min_driver_needed=min_driver,
        newest_arch=newest_arch,
        oldest_arch=oldest_arch,
        is_mixed=is_mixed,
        compatible=compatible,
        warnings=warnings,
        info=info,
    )


def find_best_driver_for_all_gpus(gpus: list[GPUInfo]) -> Optional[DriverOption]:
    """Find the best single driver package that supports ALL detected NVIDIA GPUs.

    This is the core logic for mixed-GPU setups. It:
    1. Analyzes what architectures are present
    2. Determines the minimum driver version
    3. Picks the best available package that meets the requirement
    """
    analysis = analyze_mixed_gpus(gpus)

    if not analysis.compatible:
        return None

    available = list_available_nvidia_drivers()
    if not available:
        return None

    min_needed = analysis.min_driver_needed

    # Filter to drivers that meet the minimum version
    valid_drivers = []
    for d in available:
        try:
            branch = int(d.version)
        except ValueError:
            branch = _get_driver_branch(d.version)
        if branch >= min_needed:
            valid_drivers.append(d)

    if not valid_drivers:
        return None

    # Prefer: recommended > newest version
    recommended = [d for d in valid_drivers if d.is_recommended]
    if recommended:
        return recommended[0]

    # Return newest valid driver
    return valid_drivers[0]


def list_available_nvidia_drivers() -> list[DriverOption]:
    """List available NVIDIA drivers from system repos/package managers."""
    if IS_WINDOWS or IS_WSL:
        return _list_windows_nvidia_drivers()
    if not IS_LINUX:
        return []

    drivers: list[DriverOption] = []

    # Use ubuntu-drivers to list available drivers
    out = _run(["ubuntu-drivers", "devices"])
    if not out:
        # Fallback: search apt cache
        out = _run(["apt-cache", "search", "nvidia-driver-"])
        if out:
            current = _get_current_nvidia_driver()
            for line in out.splitlines():
                match = re.match(r"(nvidia-driver-(\d+)(?:-server)?)\s*-\s*(.*)", line)
                if match:
                    pkg = match.group(1)
                    ver = match.group(2)
                    drivers.append(DriverOption(
                        package=pkg,
                        version=ver,
                        vendor="NVIDIA",
                        is_recommended=False,
                        is_installed=current.startswith(ver),
                        source="ubuntu",
                    ))
        return sorted(drivers, key=lambda d: d.version, reverse=True)

    # Parse ubuntu-drivers output
    current = _get_current_nvidia_driver()
    for line in out.splitlines():
        match = re.search(r"(nvidia-driver-\S+)\s+", line)
        if match:
            pkg = match.group(1)
            ver_match = re.search(r"nvidia-driver-(\d+)", pkg)
            ver = ver_match.group(1) if ver_match else pkg
            recommended = "recommended" in line.lower()
            drivers.append(DriverOption(
                package=pkg,
                version=ver,
                vendor="NVIDIA",
                is_recommended=recommended,
                is_installed=current.startswith(ver),
                source="ubuntu",
            ))

    return sorted(drivers, key=lambda d: (d.is_recommended, d.version), reverse=True)


def list_available_amd_drivers() -> list[DriverOption]:
    """List available AMD GPU drivers."""
    drivers: list[DriverOption] = []

    # Check for amdgpu-install / ROCm packages
    for pkg in ["amdgpu-dkms", "rocm-dkms"]:
        out = _run(["apt-cache", "policy", pkg])
        if "Candidate:" in out:
            for line in out.splitlines():
                if "Candidate:" in line:
                    ver = line.split(":", 1)[1].strip()
                    if ver and ver != "(none)":
                        drivers.append(DriverOption(
                            package=pkg,
                            version=ver,
                            vendor="AMD",
                            is_recommended=pkg == "amdgpu-dkms",
                            is_installed=_apt_installed(pkg),
                            source="ubuntu",
                        ))

    # Check for xserver-xorg-video-amdgpu (basic driver)
    out = _run(["apt-cache", "policy", "xserver-xorg-video-amdgpu"])
    if "Candidate:" in out:
        for line in out.splitlines():
            if "Candidate:" in line:
                ver = line.split(":", 1)[1].strip()
                if ver and ver != "(none)":
                    drivers.append(DriverOption(
                        package="xserver-xorg-video-amdgpu",
                        version=ver,
                        vendor="AMD",
                        is_recommended=False,
                        is_installed=_apt_installed("xserver-xorg-video-amdgpu"),
                        source="ubuntu",
                    ))

    return drivers


def list_available_intel_drivers() -> list[DriverOption]:
    """List available Intel GPU drivers."""
    drivers: list[DriverOption] = []

    for pkg in ["intel-gpu-tools", "intel-media-va-driver", "xserver-xorg-video-intel"]:
        out = _run(["apt-cache", "policy", pkg])
        if "Candidate:" in out:
            for line in out.splitlines():
                if "Candidate:" in line:
                    ver = line.split(":", 1)[1].strip()
                    if ver and ver != "(none)":
                        drivers.append(DriverOption(
                            package=pkg,
                            version=ver,
                            vendor="Intel",
                            is_recommended=pkg == "intel-media-va-driver",
                            is_installed=_apt_installed(pkg),
                            source="ubuntu",
                        ))

    return drivers


def list_available_apple_drivers() -> list[DriverOption]:
    """List Apple GPU 'drivers' — Metal is built-in, MLX is pip-installable."""
    drivers: list[DriverOption] = []

    # Metal is always available on macOS with Apple Silicon
    macos_ver = platform.mac_ver()[0] if IS_MACOS else ""
    drivers.append(DriverOption(
        package="Metal (built-in)",
        version=macos_ver or "built-in",
        vendor="Apple",
        is_recommended=True,
        is_installed=True,
        source="system",
    ))

    # Check for MLX framework
    mlx_version = _get_python_package_version("mlx")
    drivers.append(DriverOption(
        package="mlx",
        version=mlx_version or "not installed",
        vendor="Apple",
        is_recommended=True,
        is_installed=bool(mlx_version),
        source="pip",
    ))

    # Check for MLX-LM (model serving)
    mlx_lm_version = _get_python_package_version("mlx-lm")
    drivers.append(DriverOption(
        package="mlx-lm",
        version=mlx_lm_version or "not installed",
        vendor="Apple",
        is_recommended=True,
        is_installed=bool(mlx_lm_version),
        source="pip",
    ))

    # Check for mlx-vlm (vision-language models)
    mlx_vlm_version = _get_python_package_version("mlx-vlm")
    drivers.append(DriverOption(
        package="mlx-vlm",
        version=mlx_vlm_version or "not installed",
        vendor="Apple",
        is_recommended=False,
        is_installed=bool(mlx_vlm_version),
        source="pip",
    ))

    return drivers


def _get_python_package_version(package: str) -> str:
    """Get the installed version of a Python package."""
    out = _run(["python3", "-m", "pip", "show", package])
    if out:
        for line in out.splitlines():
            if line.startswith("Version:"):
                return line.split(":", 1)[1].strip()
    return ""


def install_mlx_stack(auto_yes: bool = False) -> tuple[bool, str]:
    """Install the MLX framework and MLX-LM for Apple Silicon inference."""
    packages = ["mlx", "mlx-lm"]
    cmd = ["python3", "-m", "pip", "install", "--upgrade"] + packages
    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=300,
        )
        if result.returncode == 0:
            return True, f"Successfully installed {', '.join(packages)}"
        return False, f"Installation failed:\n{result.stderr}"
    except subprocess.TimeoutExpired:
        return False, "Installation timed out after 5 minutes"
    except FileNotFoundError:
        return False, "python3 not found"


def list_drivers_for_gpu(gpu: GPUInfo) -> list[DriverOption]:
    """List available drivers for a specific GPU."""
    if gpu.vendor == "Apple":
        return list_available_apple_drivers()
    if gpu.vendor == "NVIDIA":
        return list_available_nvidia_drivers()
    elif gpu.vendor == "AMD":
        return list_available_amd_drivers()
    elif gpu.vendor == "Intel":
        return list_available_intel_drivers()
    return []


def _list_windows_nvidia_drivers() -> list[DriverOption]:
    """List NVIDIA driver info on Windows/WSL."""
    drivers: list[DriverOption] = []
    current = _get_current_nvidia_driver()
    if current:
        drivers.append(DriverOption(
            package="NVIDIA Driver (installed)",
            version=current,
            vendor="NVIDIA",
            is_recommended=True,
            is_installed=True,
            source="system",
        ))
    return drivers


def install_driver(driver: DriverOption, auto_yes: bool = False) -> tuple[bool, str]:
    """Install a driver package. Returns (success, message)."""
    if IS_WINDOWS:
        return False, "On Windows, please install GPU drivers via NVIDIA App or windows Update."
    cmd = ["sudo", "apt-get", "install", "-y" if auto_yes else "", driver.package]
    cmd = [c for c in cmd if c]  # remove empty strings

    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=600,
        )
        if result.returncode == 0:
            return True, f"Successfully installed {driver.package}"
        return False, f"Installation failed:\n{result.stderr}"
    except subprocess.TimeoutExpired:
        return False, "Installation timed out after 10 minutes"
    except FileNotFoundError:
        return False, "apt-get not found - are you on a Debian-based system?"


def install_nvidia_driver_auto() -> tuple[bool, str]:
    """Auto-install the recommended NVIDIA driver."""
    if IS_WINDOWS or IS_WSL:
        return False, "On Windows/WSL, install NVIDIA drivers via NVIDIA App or https://www.nvidia.com/drivers"
    try:
        result = subprocess.run(
            ["sudo", "ubuntu-drivers", "autoinstall"],
            capture_output=True,
            text=True,
            timeout=600,
        )
        if result.returncode == 0:
            return True, "Successfully auto-installed recommended NVIDIA driver"
        return False, f"Auto-install failed:\n{result.stderr}"
    except subprocess.TimeoutExpired:
        return False, "Installation timed out"
    except FileNotFoundError:
        return False, "ubuntu-drivers not found. Install with: sudo apt install ubuntu-drivers-common"


def install_nvidia_for_mixed_gpus(gpus: list[GPUInfo], auto_yes: bool = False) -> tuple[bool, str]:
    """Smart driver installation for mixed NVIDIA GPU setups.

    Analyzes all GPUs, finds the correct driver that supports ALL of them,
    and installs it.
    """
    analysis = analyze_mixed_gpus(gpus)

    if not analysis.compatible:
        return False, (
            "Incompatible GPU combination detected!\n"
            + "\n".join(analysis.warnings)
        )

    best = find_best_driver_for_all_gpus(gpus)

    if not best:
        # Fallback to ubuntu-drivers autoinstall
        return install_nvidia_driver_auto()

    if best.is_installed:
        return True, f"Best driver {best.package} is already installed (supports all {len(gpus)} GPUs)"

    return install_driver(best, auto_yes=auto_yes)


def setup_nvidia_persistence() -> tuple[bool, str]:
    """Enable NVIDIA persistence mode for better performance."""
    if IS_WINDOWS:
        # On Windows, persistence mode is typically enabled by default
        return True, "Persistence mode managed by Windows driver"
    out = _run(["sudo", "nvidia-smi", "-pm", "1"])
    if "Enabled" in out:
        return True, "NVIDIA persistence mode enabled"
    return False, f"Failed to enable persistence mode: {out}"


def setup_amd_rocm() -> tuple[bool, str]:
    """Install ROCm stack for AMD GPUs (Linux only)."""
    if IS_WINDOWS:
        return False, "On Windows, install AMD Adrenalin drivers from https://www.amd.com/en/support"
    try:
        result = subprocess.run(
            ["sudo", "apt-get", "install", "-y", "rocm-dkms", "rocm-libs", "rocm-dev"],
            capture_output=True,
            text=True,
            timeout=600,
        )
        if result.returncode == 0:
            return True, "ROCm stack installed successfully"
        return False, f"ROCm installation failed:\n{result.stderr}"
    except (subprocess.TimeoutExpired, FileNotFoundError) as e:
        return False, str(e)


def uninstall_driver(driver: DriverOption) -> tuple[bool, str]:
    """Uninstall a driver package."""
    try:
        result = subprocess.run(
            ["sudo", "apt-get", "remove", "-y", driver.package],
            capture_output=True,
            text=True,
            timeout=300,
        )
        if result.returncode == 0:
            return True, f"Successfully removed {driver.package}"
        return False, f"Removal failed:\n{result.stderr}"
    except (subprocess.TimeoutExpired, FileNotFoundError) as e:
        return False, str(e)

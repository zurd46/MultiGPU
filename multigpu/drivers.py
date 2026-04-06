"""Driver installation module - handles NVIDIA, AMD, and Intel GPU drivers on Ubuntu."""

from __future__ import annotations

import re
import subprocess
from dataclasses import dataclass
from typing import Optional

from .gpu_detect import GPUInfo, _run


@dataclass
class DriverOption:
    """A driver option that can be installed."""

    package: str
    version: str
    vendor: str
    is_recommended: bool
    is_installed: bool
    source: str  # "ubuntu", "ppa", "runfile", "package"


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


def list_available_nvidia_drivers() -> list[DriverOption]:
    """List available NVIDIA drivers from Ubuntu repos."""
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
    current_ver = ""

    # Check current amdgpu version
    out = _run(["modinfo", "amdgpu"])
    for line in out.splitlines():
        if line.startswith("version:"):
            current_ver = line.split(":", 1)[1].strip()
            break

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


def list_drivers_for_gpu(gpu: GPUInfo) -> list[DriverOption]:
    """List available drivers for a specific GPU."""
    if gpu.vendor == "NVIDIA":
        return list_available_nvidia_drivers()
    elif gpu.vendor == "AMD":
        return list_available_amd_drivers()
    elif gpu.vendor == "Intel":
        return list_available_intel_drivers()
    return []


def install_driver(driver: DriverOption, auto_yes: bool = False) -> tuple[bool, str]:
    """Install a driver package. Returns (success, message)."""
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
        return False, "apt-get not found - are you on Ubuntu/Debian?"


def install_nvidia_driver_auto() -> tuple[bool, str]:
    """Auto-install the recommended NVIDIA driver via ubuntu-drivers."""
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


def setup_nvidia_persistence() -> tuple[bool, str]:
    """Enable NVIDIA persistence mode for better performance."""
    out = _run(["sudo", "nvidia-smi", "-pm", "1"])
    if "Enabled" in out:
        return True, "NVIDIA persistence mode enabled"
    return False, f"Failed to enable persistence mode: {out}"


def setup_amd_rocm() -> tuple[bool, str]:
    """Install ROCm stack for AMD GPUs."""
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

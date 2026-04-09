"""GPU detection module - detects all GPUs regardless of manufacturer.

Supports: NVIDIA, AMD, Intel (Linux + Windows + WSL), Apple Silicon (macOS).
"""

from __future__ import annotations

import json
import os
import platform
import re
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from .platform_utils import (
    IS_MACOS, IS_LINUX, IS_WINDOWS, IS_WSL, IS_APPLE_SILICON, ARCH,
)


@dataclass
class GPUInfo:
    """Information about a detected GPU."""

    index: int
    pci_slot: str
    vendor: str  # "NVIDIA", "AMD", "Intel", "Apple", "Unknown"
    vendor_id: str
    device_id: str
    model: str
    subsystem: str
    driver_in_use: str
    kernel_modules: str
    vram_mb: Optional[int] = None
    numa_node: Optional[int] = None
    pcie_link_speed: str = ""
    pcie_link_width: str = ""
    power_limit_w: Optional[float] = None
    temperature_c: Optional[int] = None
    driver_version: str = ""
    compute_capability: str = ""
    uuid: str = ""
    # Multi-GPU topology
    peer_gpus: list[int] = field(default_factory=list)
    # Apple Silicon specific
    metal_family: str = ""          # e.g. "Metal 3", "Metal GPUFamily Apple 9"
    neural_engine_cores: int = 0    # ANE core count
    gpu_core_count: int = 0         # Apple GPU core count
    unified_memory: bool = False    # True for Apple unified memory architecture
    chip_name: str = ""             # e.g. "M1", "M2 Pro", "M3 Max", "M4 Ultra"

    @property
    def vendor_color(self) -> str:
        return {
            "NVIDIA": "green",
            "AMD": "red",
            "Intel": "blue",
            "Apple": "bright_white",
        }.get(self.vendor, "white")

    @property
    def short_id(self) -> str:
        return f"{self.vendor_id}:{self.device_id}"


VENDOR_MAP = {
    "10de": "NVIDIA",
    "1002": "AMD",
    "8086": "Intel",
    "106b": "Apple",
}


def _run(cmd: list[str], check: bool = False) -> str:
    """Run a command and return stdout, empty string on failure."""
    try:
        result = subprocess.run(
            cmd, capture_output=True, text=True, timeout=15, check=check
        )
        return result.stdout.strip()
    except (subprocess.SubprocessError, FileNotFoundError):
        return ""


def _parse_lspci_field(block: str, field_name: str) -> str:
    for line in block.splitlines():
        if line.strip().startswith(field_name + ":"):
            return line.split(":", 1)[1].strip()
    return ""


def _detect_vram_sysfs(pci_slot: str) -> Optional[int]:
    """Try to read VRAM from sysfs."""
    mem_path = Path(f"/sys/bus/pci/devices/{pci_slot}/mem_info_vram_total")
    if mem_path.exists():
        try:
            val = int(mem_path.read_text().strip())
            return val // (1024 * 1024)
        except (ValueError, OSError):
            pass
    return None


def _detect_vram_nvidia(index: int) -> Optional[int]:
    """Get VRAM via nvidia-smi."""
    out = _run([
        "nvidia-smi",
        f"--id={index}",
        "--query-gpu=memory.total",
        "--format=csv,noheader,nounits",
    ])
    if out:
        try:
            return int(float(out.strip().splitlines()[0]))
        except (ValueError, IndexError):
            pass
    return None


def _get_nvidia_extra(gpu: GPUInfo) -> None:
    """Enrich GPU info with nvidia-smi data."""
    out = _run([
        "nvidia-smi",
        f"--id={gpu.index}",
        "--query-gpu=driver_version,temperature.gpu,power.limit,gpu_uuid,compute_cap",
        "--format=csv,noheader,nounits",
    ])
    if not out:
        return
    parts = [p.strip() for p in out.splitlines()[0].split(",")]
    if len(parts) >= 5:
        gpu.driver_version = parts[0]
        try:
            gpu.temperature_c = int(parts[1])
        except ValueError:
            pass
        try:
            gpu.power_limit_w = float(parts[2])
        except ValueError:
            pass
        gpu.uuid = parts[3]
        gpu.compute_capability = parts[4]


def _get_nvidia_topology(gpus: list[GPUInfo]) -> None:
    """Detect NVLink / PCIe peer access between NVIDIA GPUs."""
    nvidia_gpus = [g for g in gpus if g.vendor == "NVIDIA"]
    if len(nvidia_gpus) < 2:
        return
    out = _run(["nvidia-smi", "topo", "-m"])
    if not out:
        return
    lines = out.strip().splitlines()
    if len(lines) < 2:
        return
    # Parse the topology matrix
    header = lines[0].split()
    gpu_labels = [h for h in header if h.startswith("GPU")]
    for line in lines[1:]:
        parts = line.split()
        if not parts or not parts[0].startswith("GPU"):
            continue
        try:
            src_idx = int(parts[0].replace("GPU", ""))
        except ValueError:
            continue
        for col_idx, label in enumerate(gpu_labels):
            try:
                dst_idx = int(label.replace("GPU", ""))
            except ValueError:
                continue
            if src_idx == dst_idx:
                continue
            cell_idx = col_idx + 1
            if cell_idx < len(parts):
                conn = parts[cell_idx]
                if conn in ("NV1", "NV2", "NV3", "NV4", "NV6", "NV8", "NV12", "SYS", "PIX", "PXB", "PHB", "NODE"):
                    for g in nvidia_gpus:
                        if g.index == src_idx and dst_idx not in g.peer_gpus:
                            g.peer_gpus.append(dst_idx)


def _get_pcie_info(pci_slot: str) -> tuple[str, str]:
    """Get PCIe link speed and width from lspci."""
    out = _run(["lspci", "-vvs", pci_slot])
    speed = ""
    width = ""
    for line in out.splitlines():
        if "LnkSta:" in line:
            speed_match = re.search(r"Speed\s+([\w./]+)", line)
            width_match = re.search(r"Width\s+(x\d+)", line)
            if speed_match:
                speed = speed_match.group(1)
            if width_match:
                width = width_match.group(1)
            break
    return speed, width


def _get_numa_node(pci_slot: str) -> Optional[int]:
    """Get NUMA node for a PCI device."""
    numa_path = Path(f"/sys/bus/pci/devices/{pci_slot}/numa_node")
    if numa_path.exists():
        try:
            val = int(numa_path.read_text().strip())
            return val if val >= 0 else None
        except (ValueError, OSError):
            pass
    return None


def _detect_apple_silicon() -> list[GPUInfo]:
    """Detect Apple Silicon GPU on macOS using system_profiler and sysctl."""
    gpus: list[GPUInfo] = []

    # Get GPU info via system_profiler
    out = _run(["system_profiler", "SPDisplaysDataType", "-json"])
    if not out:
        return gpus

    try:
        data = json.loads(out)
    except json.JSONDecodeError:
        return gpus

    displays = data.get("SPDisplaysDataType", [])

    # Get chip name from sysctl
    chip_name = _run(["sysctl", "-n", "machdep.cpu.brand_string"])  # e.g. "Apple M3 Max"
    if chip_name:
        chip_name = chip_name.replace("Apple ", "")
    else:
        chip_name = ""

    # Get total unified memory
    mem_out = _run(["sysctl", "-n", "hw.memsize"])
    total_mem_mb = 0
    if mem_out:
        try:
            total_mem_mb = int(mem_out) // (1024 * 1024)
        except ValueError:
            pass

    # Get ANE (Neural Engine) core count from IORegistry
    ane_cores = 0
    ane_out = _run(["ioreg", "-l", "-d", "2", "-c", "ANEDevice"])
    if ane_out:
        # Try to find neural engine cores from chip name
        ane_cores = _estimate_ane_cores(chip_name)

    for idx, display in enumerate(displays):
        model = display.get("sppci_model", "Apple GPU")
        vendor = display.get("spdisplays_vendor", "Apple")
        vendor_name = "Apple" if "apple" in vendor.lower() or "sppci_vendor_apple" in vendor.lower() else vendor
        device_id = display.get("spdisplays_device-id", "")
        vram_str = display.get("spdisplays_vram", "")
        metal_support = display.get("sppci_metal", "")

        # Parse VRAM – on Apple Silicon it's unified memory
        vram_mb = 0
        if "shared" in vram_str.lower() or vendor_name == "Apple":
            # Apple Silicon uses unified memory – GPU can access all of it
            # Estimate GPU-available memory as ~75% of total (OS + apps use the rest)
            vram_mb = total_mem_mb
        elif vram_str:
            match = re.search(r"(\d+)\s*(MB|GB)", vram_str, re.IGNORECASE)
            if match:
                val = int(match.group(1))
                if match.group(2).upper() == "GB":
                    val *= 1024
                vram_mb = val

        # GPU core count from model name or chip name
        gpu_cores = _estimate_gpu_cores(chip_name)

        # macOS Metal version as driver version
        metal_ver = metal_support or _get_metal_version()

        gpu = GPUInfo(
            index=idx,
            pci_slot="built-in",
            vendor="Apple" if vendor_name == "Apple" else vendor_name,
            vendor_id="106b",
            device_id=device_id.replace("0x", "") if device_id else "",
            model=model,
            subsystem=f"Apple {chip_name}" if chip_name else "Apple Silicon",
            driver_in_use="Metal",
            kernel_modules="AppleGPU",
            vram_mb=vram_mb,
            driver_version=metal_ver,
            metal_family=metal_support,
            neural_engine_cores=ane_cores,
            gpu_core_count=gpu_cores,
            unified_memory=True,
            chip_name=chip_name,
        )

        gpus.append(gpu)

    return gpus


def _get_metal_version() -> str:
    """Get the Metal version supported by the system."""
    out = _run(["system_profiler", "SPDisplaysDataType"])
    if out:
        for line in out.splitlines():
            if "Metal" in line and "Family" in line:
                return line.split(":", 1)[1].strip() if ":" in line else ""
            if "Metal:" in line:
                return line.split(":", 1)[1].strip()
    return "Metal"


def _estimate_gpu_cores(chip_name: str) -> int:
    """Estimate GPU core count from Apple chip name."""
    chip = chip_name.lower()
    # M4 family
    if "m4 ultra" in chip:
        return 80
    if "m4 max" in chip:
        return 40
    if "m4 pro" in chip:
        return 20
    if "m4" in chip:
        return 10
    # M3 family
    if "m3 ultra" in chip:
        return 76
    if "m3 max" in chip:
        return 40
    if "m3 pro" in chip:
        return 18
    if "m3" in chip:
        return 10
    # M2 family
    if "m2 ultra" in chip:
        return 76
    if "m2 max" in chip:
        return 38
    if "m2 pro" in chip:
        return 19
    if "m2" in chip:
        return 10
    # M1 family
    if "m1 ultra" in chip:
        return 64
    if "m1 max" in chip:
        return 32
    if "m1 pro" in chip:
        return 16
    if "m1" in chip:
        return 8
    return 0


def _estimate_ane_cores(chip_name: str) -> int:
    """Estimate Neural Engine core count from Apple chip name."""
    chip = chip_name.lower()
    if "m4" in chip:
        if "ultra" in chip:
            return 32
        return 16
    if "m3" in chip:
        if "ultra" in chip:
            return 32
        return 16
    if "m2" in chip:
        if "ultra" in chip:
            return 32
        return 16
    if "m1" in chip:
        if "ultra" in chip:
            return 32
        return 16
    return 0


def _get_apple_thermal() -> Optional[int]:
    """Get approximate GPU temperature on macOS (requires powermetrics or iStats)."""
    # Try iStats gem first
    out = _run(["istats", "cpu", "temp", "--value-only"])
    if out:
        try:
            return int(float(out.strip()))
        except ValueError:
            pass
    return None


def _detect_windows_gpus() -> list[GPUInfo]:
    """Detect GPUs on Windows using nvidia-smi and WMI/PowerShell."""
    gpus: list[GPUInfo] = []
    gpu_index = 0

    # ── NVIDIA GPUs via nvidia-smi (works on Windows) ──
    nvidia_out = _run(["nvidia-smi",
        "--query-gpu=name,memory.total,driver_version,temperature.gpu,power.limit,gpu_uuid,compute_cap",
        "--format=csv,noheader,nounits"])
    if nvidia_out:
        for line in nvidia_out.splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) < 7:
                continue
            model = parts[0]
            vram_mb = 0
            try:
                vram_mb = int(float(parts[1]))
            except (ValueError, IndexError):
                pass
            driver_ver = parts[2] if len(parts) > 2 else ""
            temp = None
            try:
                temp = int(parts[3])
            except (ValueError, IndexError):
                pass
            power = None
            try:
                power = float(parts[4])
            except (ValueError, IndexError):
                pass
            uuid = parts[5] if len(parts) > 5 else ""
            compute_cap = parts[6] if len(parts) > 6 else ""

            gpu = GPUInfo(
                index=gpu_index,
                pci_slot=f"nvidia-{gpu_index}",
                vendor="NVIDIA",
                vendor_id="10de",
                device_id="",
                model=model,
                subsystem="",
                driver_in_use="nvidia",
                kernel_modules="nvlddmkm",
                vram_mb=vram_mb,
                driver_version=driver_ver,
                temperature_c=temp,
                power_limit_w=power,
                uuid=uuid,
                compute_capability=compute_cap,
            )
            gpus.append(gpu)
            gpu_index += 1

    # ── All GPUs via PowerShell/WMI (fallback + non-NVIDIA) ──
    ps_cmd = (
        'Get-CimInstance Win32_VideoController | '
        'Select-Object Name, AdapterRAM, DriverVersion, VideoProcessor | '
        'ConvertTo-Json'
    )
    wmi_out = _run(["powershell", "-NoProfile", "-Command", ps_cmd])
    if wmi_out:
        try:
            wmi_data = json.loads(wmi_out)
            if isinstance(wmi_data, dict):
                wmi_data = [wmi_data]
            for entry in wmi_data:
                name = entry.get("Name", "Unknown GPU")
                # Skip if already detected by nvidia-smi
                if any(g.model == name for g in gpus):
                    continue
                adapter_ram = entry.get("AdapterRAM", 0)
                vram_mb = int(adapter_ram // (1024 * 1024)) if adapter_ram else None
                driver_ver = entry.get("DriverVersion", "")
                # Determine vendor from name
                name_lower = name.lower()
                if "nvidia" in name_lower or "geforce" in name_lower or "rtx" in name_lower or "gtx" in name_lower:
                    vendor = "NVIDIA"
                    vendor_id = "10de"
                elif "amd" in name_lower or "radeon" in name_lower or "rx " in name_lower:
                    vendor = "AMD"
                    vendor_id = "1002"
                elif "intel" in name_lower or "arc" in name_lower or "iris" in name_lower:
                    vendor = "Intel"
                    vendor_id = "8086"
                else:
                    vendor = "Unknown"
                    vendor_id = ""

                gpu = GPUInfo(
                    index=gpu_index,
                    pci_slot=f"wmi-{gpu_index}",
                    vendor=vendor,
                    vendor_id=vendor_id,
                    device_id="",
                    model=name,
                    subsystem="",
                    driver_in_use=driver_ver,
                    kernel_modules="",
                    vram_mb=vram_mb,
                    driver_version=driver_ver,
                )
                gpus.append(gpu)
                gpu_index += 1
        except (json.JSONDecodeError, TypeError):
            pass

    return gpus


def detect_gpus() -> list[GPUInfo]:
    """Detect all GPUs in the system.

    On macOS: uses system_profiler for Apple Silicon / Metal GPUs.
    On Windows: uses nvidia-smi + WMI/PowerShell.
    On Linux/WSL: uses lspci + nvidia-smi for NVIDIA / AMD / Intel GPUs.
    """
    gpus: list[GPUInfo] = []

    if IS_MACOS:
        gpus = _detect_apple_silicon()
        # Try to get temperature
        temp = _get_apple_thermal()
        if temp is not None:
            for gpu in gpus:
                gpu.temperature_c = temp
        return gpus

    if IS_WINDOWS:
        gpus = _detect_windows_gpus()
        # Sort and re-index
        vendor_order = {"NVIDIA": 0, "AMD": 1, "Intel": 2, "Unknown": 3}
        gpus.sort(key=lambda g: (vendor_order.get(g.vendor, 3), -(g.vram_mb or 0)))
        for i, gpu in enumerate(gpus):
            gpu.index = i
        return gpus

    # ── Linux / WSL: Use lspci to find all VGA / 3D controllers ──
    out = _run(["lspci", "-nn", "-D"])
    if not out:
        return gpus

    gpu_index = 0
    nvidia_idx = 0

    for line in out.splitlines():
        # Match VGA compatible controller or 3D controller
        if not re.search(r"(VGA compatible controller|3D controller|Display controller)", line):
            continue

        # Parse PCI slot
        pci_slot = line.split()[0]

        # Extract vendor:device IDs like [10de:2204]
        id_match = re.search(r"\[([0-9a-f]{4}):([0-9a-f]{4})\]", line)
        if not id_match:
            continue

        vendor_id = id_match.group(1)
        device_id = id_match.group(2)
        vendor = VENDOR_MAP.get(vendor_id, "Unknown")

        # Get the model name from the line
        # Format: SLOT Class: Vendor Model [vid:did]
        model_match = re.search(r"(?:VGA compatible controller|3D controller|Display controller):\s*(.+?)\s*\[", line)
        model = model_match.group(1).strip() if model_match else "Unknown GPU"

        # Get detailed info
        detail = _run(["lspci", "-vs", pci_slot])
        subsystem = _parse_lspci_field(detail, "Subsystem")
        driver_in_use = _parse_lspci_field(detail, "Kernel driver in use")
        kernel_modules = _parse_lspci_field(detail, "Kernel modules")

        # PCIe info
        pcie_speed, pcie_width = _get_pcie_info(pci_slot)

        # NUMA node
        numa = _get_numa_node(pci_slot)

        gpu = GPUInfo(
            index=gpu_index,
            pci_slot=pci_slot,
            vendor=vendor,
            vendor_id=vendor_id,
            device_id=device_id,
            model=model,
            subsystem=subsystem,
            driver_in_use=driver_in_use,
            kernel_modules=kernel_modules,
            pcie_link_speed=pcie_speed,
            pcie_link_width=pcie_width,
            numa_node=numa,
        )

        # VRAM detection
        vram = _detect_vram_sysfs(pci_slot)
        if vram is None and vendor == "NVIDIA":
            vram = _detect_vram_nvidia(nvidia_idx)
        gpu.vram_mb = vram

        # NVIDIA-specific enrichment
        if vendor == "NVIDIA":
            _get_nvidia_extra(gpu)
            nvidia_idx += 1

        # AMD driver version
        if vendor == "AMD" and driver_in_use == "amdgpu":
            ver_path = Path("/sys/module/amdgpu/version")
            if ver_path.exists():
                try:
                    gpu.driver_version = ver_path.read_text().strip()
                except OSError:
                    pass

        gpus.append(gpu)
        gpu_index += 1

    # Detect topology for NVIDIA GPUs
    _get_nvidia_topology(gpus)

    # Sort: NVIDIA first, then AMD, then Intel, then by VRAM descending
    vendor_order = {"NVIDIA": 0, "AMD": 1, "Intel": 2, "Unknown": 3}
    gpus.sort(key=lambda g: (vendor_order.get(g.vendor, 3), -(g.vram_mb or 0)))

    # Re-index after sorting
    for i, gpu in enumerate(gpus):
        gpu.index = i

    return gpus


def get_nvidia_gpu_count() -> int:
    """Get the number of NVIDIA GPUs via nvidia-smi."""
    out = _run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"])
    if out:
        return len(out.strip().splitlines())
    return 0


def check_nvlink_active(gpu_a: int, gpu_b: int) -> bool:
    """Check if NVLink is active between two GPUs."""
    out = _run(["nvidia-smi", "nvlink", "-s", "-i", str(gpu_a)])
    return bool(out and "inactive" not in out.lower())

# MultiGPU

**GPU Driver Manager & vLLM Multi-GPU Optimizer**

A powerful CLI tool that automatically detects all GPUs (NVIDIA, AMD, Intel), installs the correct drivers, and optimizes multi-GPU setups for vLLM inference. One command does everything.

```
 ███╗   ███╗██╗   ██╗██╗  ████████╗██╗ ██████╗ ██████╗ ██╗   ██╗
 ████╗ ████║██║   ██║██║  ╚══██╔══╝██║██╔════╝ ██╔══██╗██║   ██║
 ██╔████╔██║██║   ██║██║     ██║   ██║██║  ███╗██████╔╝██║   ██║
 ██║╚██╔╝██║██║   ██║██║     ██║   ██║██║   ██║██╔═══╝ ██║   ██║
 ██║ ╚═╝ ██║╚██████╔╝███████╗██║   ██║╚██████╔╝██║     ╚██████╔╝
 ╚═╝     ╚═╝ ╚═════╝ ╚══════╝╚═╝   ╚═╝ ╚═════╝ ╚═╝      ╚═════╝
```

## Installation

```bash
git clone https://github.com/zurd46/multigpu.git
cd multigpu
chmod +x install.sh
./install.sh
```

Or manually:
```bash
pip install .
```

## Quick Start

### Just run it — everything happens automatically

```bash
multigpu
```

On every start, MultiGPU automatically:
- Scans all GPUs (any vendor)
- Shows VRAM, driver status, PCIe config, temperature per GPU
- Checks driver availability for each GPU model
- Calculates optimal vLLM settings (tensor parallelism, memory, dtype)
- Shows readiness status for multi-GPU inference

### One-command full setup

```bash
multigpu auto
```

This single command does everything:
1. Detects all GPUs
2. Installs/updates the correct driver for each GPU (real `apt` installation via `ubuntu-drivers` / package manager)
3. Applies system optimizations (persistence mode, CPU governor, NCCL tuning)
4. Calculates and shows optimal vLLM configuration
5. Generates a ready-to-use `launch_vllm.sh` script

Skip all prompts with `-y`:
```bash
multigpu auto -y
```

## All Commands

| Command | What it does |
|---------|-------------|
| `multigpu` | **Auto-scan**: detect GPUs, drivers, VRAM, vLLM settings |
| `multigpu auto` | **Full setup**: install drivers + optimize + configure vLLM |
| `multigpu auto -y` | Same as above, no prompts |
| `multigpu detect` | Detect and display all GPUs |
| `multigpu detect --json` | Output GPU info as JSON |
| `multigpu drivers` | List available drivers per GPU |
| `multigpu drivers install --auto` | Auto-install recommended NVIDIA driver |
| `multigpu drivers install nvidia-driver-550` | Install specific driver package |
| `multigpu vllm config` | Show optimal vLLM configuration |
| `multigpu vllm launch <model>` | Generate optimized launch command |
| `multigpu vllm script <model>` | Generate launch script file |
| `multigpu docker run <model>` | Run vLLM in Docker with all GPUs |
| `multigpu docker compose <model>` | Generate docker-compose.yml |
| `multigpu docker setup` | Install Docker + NVIDIA Container Toolkit |
| `multigpu api set-key --generate` | Generate API authentication key |
| `multigpu api ngrok-start` | Expose API via ngrok tunnel |
| `multigpu optimize` | Apply system-level optimizations |
| `multigpu status` | Full system status dashboard |

## How Driver Installation Works

MultiGPU uses **real system package management** — no fake or simulated installs:

- **NVIDIA GPUs**: Uses `ubuntu-drivers autoinstall` to install the recommended driver for your exact GPU model, or `apt-get install nvidia-driver-XXX` for specific versions
- **AMD GPUs**: Installs the ROCm stack (`rocm-dkms`, `rocm-libs`) via apt for compute workloads
- **Intel GPUs**: Installs `intel-media-va-driver` and related packages via apt

Driver packages come from official Ubuntu/Debian repositories and vendor PPAs.

## How vLLM Optimization Works

MultiGPU analyzes your hardware and calculates:

- **Tensor Parallelism**: Automatically set to match GPU count (when VRAM is similar)
- **GPU Memory Utilization**: Tuned based on VRAM size (85-95%)
- **Data Type**: `bfloat16` for Ampere+ (sm_80+), `float16` for Volta/Turing
- **Max Context Length**: Based on total VRAM across all GPUs
- **NCCL Settings**: P2P, NVLink detection, NUMA-aware configuration
- **Concurrent Sequences**: Scaled based on available VRAM

## Features

| Feature | Description |
|---------|-------------|
| **Auto Dashboard** | Full system scan on every startup |
| **One-Command Setup** | `multigpu auto` does everything |
| **GPU Detection** | Detects NVIDIA, AMD, Intel GPUs via lspci + vendor tools |
| **Real Driver Install** | Installs actual drivers via apt/ubuntu-drivers |
| **Multi-GPU Topology** | NVLink, PCIe, NUMA node detection |
| **vLLM Optimizer** | Tensor parallelism, memory, dtype, NCCL tuning |
| **API Security** | API key generation, bearer auth, CORS |
| **ngrok Tunnels** | Secure API tunneling with auth |
| **Docker Support** | vLLM in Docker with GPU passthrough |
| **System Tuning** | CPU governor, persistence mode, hugepages |

## Requirements

- **OS**: Linux (Ubuntu 20.04+, Debian 11+ recommended)
- **Python**: 3.9+
- **System**: `lspci` (pciutils package)
- **Optional**: `ubuntu-drivers-common`, Docker, ngrok

## Architecture

```
multigpu/
├── __init__.py          # Package version
├── cli.py               # Main CLI with auto-scan dashboard
├── gpu_detect.py        # GPU detection (all vendors)
├── drivers.py           # Real driver installation via apt
├── vllm_config.py       # vLLM optimization engine
├── api_manager.py       # API auth & ngrok tunnels
├── docker_manager.py    # Docker container management
└── ui.py                # Rich terminal UI components
```

## License

MIT

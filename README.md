# MultiGPU

**GPU Driver Manager & vLLM / MLX Multi-GPU Inference Optimizer**

A cross-platform CLI tool that detects GPUs, manages drivers, and optimizes AI inference configurations for NVIDIA (Linux/Windows/WSL), AMD (Linux), Intel (Linux), and **Apple Silicon (macOS) with MLX**.

## ✨ Features

| Feature | Linux | macOS | Windows | WSL |
|---------|:-----:|:-----:|:-------:|:---:|
| GPU Detection (NVIDIA/AMD/Intel) | ✅ | — | ✅ | ✅ |
| Apple Silicon GPU Detection | — | ✅ | — | — |
| MLX / MLX-LM Inference | — | ✅ | — | — |
| Driver Installation & Management | ✅ | ✅ (MLX) | ℹ️ Info | ℹ️ Info |
| Mixed NVIDIA GPU Analysis | ✅ | — | ✅ | ✅ |
| vLLM Configuration & Optimization | ✅ | — | ✅ | ✅ |
| Docker + GPU Passthrough | ✅ | — | ✅ | ✅ |
| MLX-LM Native Server | — | ✅ | — | — |
| API Key Management | ✅ | ✅ | ✅ | ✅ |
| ngrok Tunnels | ✅ | ✅ | ✅ | ✅ |
| System Optimizations | ✅ | ✅ | ✅ | ✅ |

## 🚀 Quick Start

### macOS (Apple Silicon)

```bash
# Install
./install.sh

# Or manually
pip install -e .
pip install mlx mlx-lm

# Use
multigpu                              # Show system dashboard
multigpu mlx run mlx-community/Llama-3.1-8B-Instruct-4bit
```

### Linux (Ubuntu/Debian)

```bash
# Install
./install.sh

# Use
multigpu                              # Show system dashboard
multigpu auto                         # Full automatic setup
multigpu docker run meta-llama/Llama-3.1-8B-Instruct
```

### Windows (PowerShell)

```powershell
# Install
.\install.ps1

# Use
multigpu                              # Show system dashboard
multigpu detect                       # Detect GPUs
multigpu status                       # Full status
```

### WSL (Windows Subsystem for Linux)

```bash
# Inside WSL Ubuntu
./install.sh                          # Auto-detects WSL
multigpu detect                       # GPUs via CUDA on WSL
multigpu docker run <model>           # Docker with GPU passthrough
```

## 📋 Commands

| Command | Description |
|---------|-------------|
| `multigpu` | Show full system dashboard |
| `multigpu auto` | Automatic setup (detect → drivers → optimize → config) |
| `multigpu detect` | Detect and display all GPUs |
| `multigpu drivers` | List available drivers for all GPUs |
| `multigpu drivers install --auto` | Auto-install best GPU driver / MLX |
| `multigpu vllm` | Show optimal vLLM / MLX configuration |
| `multigpu vllm launch <model>` | Generate optimized launch command |
| `multigpu vllm script <model>` | Save launch script to file |
| `multigpu mlx run <model>` | Start MLX-LM server (macOS) |
| `multigpu mlx status` | Check MLX-LM server status |
| `multigpu docker run <model>` | Run vLLM in Docker with all GPUs |
| `multigpu docker compose <model>` | Generate docker-compose.yml |
| `multigpu api set-key --generate` | Generate API authentication key |
| `multigpu api ngrok-start` | Start ngrok tunnel for remote access |
| `multigpu optimize` | Apply system-level optimizations |
| `multigpu status` | Full system status dashboard |

## 🍎 Apple Silicon / MLX Support

MultiGPU provides **full Apple Silicon support** with MLX framework integration:

### What's Supported

- **GPU Detection**: Detects Apple Silicon GPU via `system_profiler`, including chip name (M1/M2/M3/M4), GPU core count, Neural Engine cores, and unified memory size
- **MLX Framework**: Auto-installs and manages Apple's MLX machine learning framework
- **MLX-LM Server**: Native OpenAI-compatible API server for running LLMs on Apple Silicon
- **Metal Acceleration**: Full Metal GPU acceleration for inference
- **Model Recommendations**: Suggests MLX-optimized models from `mlx-community` on HuggingFace
- **Memory-Aware Config**: Automatically configures based on unified memory size (8GB → 192GB)
- **bfloat16 Support**: Auto-detects M3+ chips for bfloat16 inference
- **Quantization Guidance**: Recommends 4-bit/8-bit quantization based on available memory

### Apple Silicon Example

```bash
# One-command setup
multigpu auto

# Run a model
multigpu mlx run mlx-community/Llama-3.1-8B-Instruct-4bit

# API is now available at http://localhost:8000/v1
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model": "mlx-community/Llama-3.1-8B-Instruct-4bit", "messages": [{"role": "user", "content": "Hello!"}]}'
```

### Suggested Models by Memory

| Memory | Model | Quantization |
|--------|-------|-------------|
| 8 GB | SmolLM2-1.7B-Instruct | 4-bit |
| 16 GB | Llama-3.1-8B-Instruct | 4-bit |
| 32 GB | Qwen2.5-32B-Instruct | 4-bit |
| 64 GB | Llama-3.1-70B-Instruct | 8-bit |
| 96 GB | Qwen2.5-72B-Instruct | 4-bit |
| 192 GB | Llama-3.1-405B-Instruct | 4-bit |

## 🖥️ Platform Architecture

### `platform_utils.py` — Cross-Platform Utilities

Central module that provides:
- `IS_MACOS`, `IS_LINUX`, `IS_WINDOWS`, `IS_WSL` — Platform booleans
- `IS_APPLE_SILICON` — Apple Silicon detection
- `ARCH` — System architecture
- `get_platform_name()` — Human-readable platform name
- `find_processes()` / `kill_process_by_pattern()` — Cross-platform process management

### GPU Detection Flow

```
macOS    → system_profiler (SPDisplaysDataType) → Apple GPU
Windows  → nvidia-smi + WMI/PowerShell           → NVIDIA/AMD/Intel
Linux    → lspci + nvidia-smi                    → NVIDIA/AMD/Intel
WSL      → nvidia-smi (via Windows host)         → NVIDIA
```

### Inference Backend Selection

```
Apple Silicon  → MLX-LM (Metal GPU acceleration)
NVIDIA GPUs    → vLLM (CUDA/NCCL tensor parallelism)
AMD GPUs       → vLLM (ROCm)
```

## 🔧 Mixed NVIDIA GPU Support

When you have multiple NVIDIA GPUs from different generations:

```
GPU 0: RTX 3090 (Ampere)     → needs driver 470+
GPU 1: RTX 5060 Ti (Blackwell) → needs driver 570+
```

MultiGPU automatically:
1. Detects each GPU's architecture via PCI device ID
2. Calculates the minimum driver version for ALL GPUs
3. Finds and installs the correct unified driver
4. Warns about incompatible combinations (e.g., Kepler + Blackwell)
5. Configures tensor parallelism optimally

## 🐳 Docker GPU Support

### Linux
```bash
multigpu docker setup                    # Install Docker + NVIDIA Container Toolkit
multigpu docker run <model>              # Start vLLM with all GPUs
```

### WSL
```bash
# Docker Desktop for Windows with WSL2 backend required
multigpu docker run <model>              # GPU passthrough via CUDA on WSL
```

### macOS
Docker on macOS does **not** support GPU passthrough. Use native MLX-LM instead:
```bash
multigpu mlx run <model>
```

## 📦 Installation

### From Source

```bash
git clone https://github.com/zurd46/MultiGPU.git
cd MultiGPU

# macOS / Linux / WSL
./install.sh

# Windows
.\install.ps1

# Or with pip
pip install -e .
```

### Requirements

- **Python 3.9+**
- **macOS**: Apple Silicon (M1+) for MLX
- **Linux**: `pciutils` for GPU detection, `ubuntu-drivers-common` for driver management
- **Windows**: PowerShell 5.1+, NVIDIA drivers for GPU support

## 📄 License

MIT License — see [LICENSE](LICENSE).
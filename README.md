# MultiGPU

**GPU Driver Manager & vLLM Optimizer CLI Tool for Ubuntu**

A powerful, easy-to-use CLI tool that detects all GPUs (NVIDIA, AMD, Intel), installs the latest drivers, and optimizes multi-GPU setups for vLLM inference.

```
 ███╗   ███╗██╗   ██╗██╗  ████████╗██╗ ██████╗ ██████╗ ██╗   ██╗
 ████╗ ████║██║   ██║██║  ╚══██╔══╝██║██╔════╝ ██╔══██╗██║   ██║
 ██╔████╔██║██║   ██║██║     ██║   ██║██║  ███╗██████╔╝██║   ██║
 ██║╚██╔╝██║██║   ██║██║     ██║   ██║██║   ██║██╔═══╝ ██║   ██║
 ██║ ╚═╝ ██║╚██████╔╝███████╗██║   ██║╚██████╔╝██║     ╚██████╔╝
 ╚═╝     ╚═╝ ╚═════╝ ╚══════╝╚═╝   ╚═╝ ╚═════╝ ╚═╝      ╚═════╝
```

## Installation

### Quick Install (recommended)
```bash
git clone https://github.com/zurd46/multigpu.git
cd multigpu
chmod +x install.sh
./install.sh
```

### Manual Install
```bash
pip install .
```

### System-wide Install
```bash
sudo pip install .
```

## Usage

### Show All Commands
```bash
multigpu
```

### Detect GPUs
```bash
# Display all GPUs with details
multigpu detect

# Output as JSON
multigpu detect --json
```

### Driver Management
```bash
# List available drivers for all GPUs
multigpu drivers list

# Auto-install recommended NVIDIA driver
multigpu drivers install --auto

# Install a specific driver
multigpu drivers install nvidia-driver-550

# Install driver for a specific GPU
multigpu drivers install --gpu 0
```

### vLLM Optimization
```bash
# Show optimal vLLM config for your GPUs
multigpu vllm config

# Generate launch command for a model
multigpu vllm launch meta-llama/Llama-3.1-8B-Instruct

# Generate a launch script
multigpu vllm script meta-llama/Llama-3.1-70B-Instruct -o run.sh
```

### API Management
```bash
# Show API status
multigpu api status

# Generate and set an API key
multigpu api set-key --generate

# Set a specific API key with bearer auth
multigpu api set-key --key "my-secret-key" --method bearer

# Set CORS origins
multigpu api set-cors https://myapp.com https://admin.myapp.com
```

### ngrok Tunnels
```bash
# Install ngrok
multigpu api ngrok-install

# Setup ngrok with authtoken
multigpu api ngrok-setup --token YOUR_NGROK_TOKEN

# Start a tunnel to the vLLM API
multigpu api ngrok-start --port 8000

# Start with basic auth protection
multigpu api ngrok-start --port 8000 --auth "admin:secretpassword"

# Stop all tunnels
multigpu api ngrok-stop
```

### Docker (vLLM in Container)
```bash
# Setup Docker + NVIDIA Container Toolkit
multigpu docker setup

# Run vLLM in Docker with all GPUs
multigpu docker run meta-llama/Llama-3.1-8B-Instruct

# Run with specific options
multigpu docker run meta-llama/Llama-3.1-70B-Instruct \
  --port 8080 \
  --gpus "0,1" \
  --api-key "my-key" \
  --hf-token "hf_xxx"

# Generate docker-compose.yml
multigpu docker compose meta-llama/Llama-3.1-8B-Instruct --api-key "my-key"

# View logs
multigpu docker logs

# Stop container
multigpu docker stop
```

### System Optimization
```bash
# Apply system optimizations (persistence mode, CPU governor, etc.)
multigpu optimize
```

### Full System Status
```bash
# Show complete status: GPUs, drivers, vLLM config, API, Docker
multigpu status
```

## Features

| Feature | Description |
|---------|-------------|
| **GPU Detection** | Detects NVIDIA, AMD, Intel GPUs via lspci + vendor tools |
| **Driver Management** | Lists and installs the latest drivers for your exact GPU model |
| **Multi-GPU Support** | Detects topology, NVLink, NUMA nodes, PCIe config |
| **vLLM Optimizer** | Calculates optimal tensor parallelism, memory, dtype settings |
| **API Security** | API key generation, bearer/API-key auth, CORS configuration |
| **ngrok Tunnels** | One-command tunnel setup with auth protection |
| **Docker Support** | Run vLLM in Docker with full GPU passthrough |
| **System Tuning** | CPU governor, persistence mode, NCCL optimizations |

## Requirements

- **OS**: Ubuntu 20.04+ / Debian 11+
- **Python**: 3.9+
- **System**: `lspci` (pciutils), `ubuntu-drivers-common`
- **Optional**: Docker, ngrok, NVIDIA/AMD GPU drivers

## Architecture

```
multigpu/
├── __init__.py          # Package version
├── cli.py               # Main CLI (click-based)
├── gpu_detect.py        # GPU detection (all vendors)
├── drivers.py           # Driver installation
├── vllm_config.py       # vLLM optimization engine
├── api_manager.py       # API auth & ngrok tunnels
├── docker_manager.py    # Docker container management
└── ui.py                # Rich terminal UI components
```

## License

MIT

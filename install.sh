#!/bin/bash
# ============================================
# MultiGPU - Cross-Platform Installation Script
# Supports: Ubuntu/Debian (Linux), WSL, and macOS (Apple Silicon)
# For Windows: use install.ps1 (PowerShell)
# ============================================

set -e

CYAN='\033[0;36m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
NC='\033[0m'
BOLD='\033[1m'

echo -e "${CYAN}"
echo "  ███╗   ███╗██╗   ██╗██╗  ████████╗██╗ ██████╗ ██████╗ ██╗   ██╗"
echo "  ████╗ ████║██║   ██║██║  ╚══██╔══╝██║██╔════╝ ██╔══██╗██║   ██║"
echo "  ██╔████╔██║██║   ██║██║     ██║   ██║██║  ███╗██████╔╝██║   ██║"
echo "  ██║╚██╔╝██║██║   ██║██║     ██║   ██║██║   ██║██╔═══╝ ██║   ██║"
echo "  ██║ ╚═╝ ██║╚██████╔╝███████╗██║   ██║╚██████╔╝██║     ╚██████╔╝"
echo "  ╚═╝     ╚═╝ ╚═════╝ ╚══════╝╚═╝   ╚═╝ ╚═════╝ ╚═╝      ╚═════╝"
echo -e "${NC}"
echo -e "  ${BOLD}GPU Driver Manager & Inference Optimizer - Installer${NC}"
echo ""

# Get the directory where this script lives
SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"

# Detect platform
OS="$(uname -s)"

if [ "$OS" = "Darwin" ]; then
    # ──────────────────────────────────────────
    # macOS Installation (Apple Silicon / Metal / MLX)
    # ──────────────────────────────────────────
    echo -e "  ${CYAN}Platform:${NC} macOS ($(uname -m))"

    # Check for Apple Silicon
    ARCH="$(uname -m)"
    if [ "$ARCH" != "arm64" ]; then
        echo -e "  ${YELLOW}⚠${NC} Intel Mac detected — MLX requires Apple Silicon (M1+)"
        echo -e "  ${YELLOW}⚠${NC} Installation will continue but MLX features won't work"
    else
        echo -e "  ${GREEN}✓${NC} Apple Silicon detected"
    fi
    echo ""

    echo -e "${CYAN}[1/4]${NC} Checking system dependencies..."

    # Check for Python 3
    if ! command -v python3 &> /dev/null; then
        echo -e "  ${YELLOW}⚠${NC} Python 3 not found"
        if command -v brew &> /dev/null; then
            echo -e "  Installing Python 3 via Homebrew..."
            brew install python3
        else
            echo -e "  ${RED}✗ Please install Python 3: https://www.python.org/downloads/${NC}"
            exit 1
        fi
    fi
    echo -e "  ${GREEN}✓${NC} Python 3: $(python3 --version)"

    # Check for pip
    if ! python3 -m pip --version &> /dev/null; then
        echo -e "  ${YELLOW}⚠${NC} pip not found, installing..."
        python3 -m ensurepip --upgrade 2>/dev/null || true
    fi
    echo -e "  ${GREEN}✓${NC} pip available"

    echo -e "${CYAN}[2/4]${NC} Installing MLX framework for Apple Silicon..."

    if [ "$ARCH" = "arm64" ]; then
        python3 -m pip install --upgrade mlx mlx-lm 2>/dev/null || \
        pip3 install --upgrade mlx mlx-lm 2>/dev/null || \
        echo -e "  ${YELLOW}⚠${NC} Could not auto-install MLX — install manually: pip install mlx mlx-lm"

        # Verify MLX
        if python3 -c "import mlx" 2>/dev/null; then
            MLX_VER=$(python3 -c "import mlx; print(mlx.__version__)" 2>/dev/null || echo "installed")
            echo -e "  ${GREEN}✓${NC} MLX ${MLX_VER}"
        else
            echo -e "  ${YELLOW}⚠${NC} MLX could not be verified — try: pip install mlx"
        fi

        if python3 -c "import mlx_lm" 2>/dev/null; then
            echo -e "  ${GREEN}✓${NC} MLX-LM installed (OpenAI-compatible server)"
        else
            echo -e "  ${YELLOW}⚠${NC} MLX-LM could not be verified — try: pip install mlx-lm"
        fi
    else
        echo -e "  ${YELLOW}⚠${NC} Skipping MLX (requires Apple Silicon)"
    fi

    echo -e "${CYAN}[3/4]${NC} Installing MultiGPU CLI tool..."

    pip3 install "$SCRIPT_DIR" 2>/dev/null || \
    python3 -m pip install "$SCRIPT_DIR"

    echo -e "  ${GREEN}✓${NC} MultiGPU CLI installed"

    echo -e "${CYAN}[4/4]${NC} Verifying installation..."

    if command -v multigpu &> /dev/null; then
        echo -e "  ${GREEN}✓${NC} 'multigpu' command is available"
    else
        export PATH="$HOME/.local/bin:$PATH"
        if command -v multigpu &> /dev/null; then
            echo -e "  ${GREEN}✓${NC} 'multigpu' command available at ~/.local/bin/multigpu"
            echo -e "  ${YELLOW}⚠${NC} Add to your PATH: export PATH=\"\$HOME/.local/bin:\$PATH\""
            echo -e "    Add this to ~/.zshrc for persistence"
        else
            echo -e "  ${YELLOW}⚠${NC} 'multigpu' not in PATH, but installed. Try: python3 -m multigpu.cli"
        fi
    fi

    echo ""
    echo -e "${GREEN}${BOLD}Installation complete!${NC}"
    echo ""
    echo -e "  ${BOLD}Quick Start (Apple Silicon):${NC}"
    echo -e "    ${CYAN}multigpu${NC}                Show system dashboard"
    echo -e "    ${CYAN}multigpu detect${NC}         Detect Apple GPU & Metal"
    echo -e "    ${CYAN}multigpu drivers${NC}        Check Metal & MLX status"
    echo -e "    ${CYAN}multigpu mlx run <model>${NC} Start MLX-LM inference server"
    echo -e "    ${CYAN}multigpu optimize${NC}       Apply macOS optimizations"
    echo -e "    ${CYAN}multigpu status${NC}         Full system status"
    echo ""
    echo -e "  ${BOLD}Example:${NC}"
    echo -e "    ${CYAN}multigpu mlx run mlx-community/Llama-3.1-8B-Instruct-4bit${NC}"
    echo ""

elif command -v apt-get &> /dev/null; then
    # ──────────────────────────────────────────
    # Linux / WSL (Ubuntu/Debian) Installation
    # ──────────────────────────────────────────

    # Detect WSL
    IS_WSL=false
    if grep -qi microsoft /proc/version 2>/dev/null; then
        IS_WSL=true
        echo -e "  ${CYAN}Platform:${NC} WSL (Windows Subsystem for Linux) ($(uname -m))"
    else
        echo -e "  ${CYAN}Platform:${NC} Linux ($(uname -m))"
    fi
    echo ""

    echo -e "${CYAN}[1/4]${NC} Checking system dependencies..."

    # Install system dependencies
    DEPS=""
    if ! command -v lspci &> /dev/null; then
        DEPS="$DEPS pciutils"
    fi
    if ! command -v python3 &> /dev/null; then
        DEPS="$DEPS python3"
    fi
    if ! command -v pip3 &> /dev/null && ! command -v pipx &> /dev/null; then
        DEPS="$DEPS python3-pip"
    fi

    if [ -n "$DEPS" ]; then
        echo -e "  Installing:${DEPS}"
        sudo apt-get update -qq
        sudo apt-get install -y $DEPS
        echo -e "  ${GREEN}✓${NC} System dependencies installed"
    else
        echo -e "  ${GREEN}✓${NC} All system dependencies present"
    fi

    if [ "$IS_WSL" = true ]; then
        echo -e "${CYAN}[2/4]${NC} Checking WSL GPU support..."
        # In WSL, NVIDIA drivers come from Windows host
        if command -v nvidia-smi &> /dev/null; then
            NVIDIA_VER=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | head -1)
            echo -e "  ${GREEN}✓${NC} NVIDIA driver accessible via WSL: ${NVIDIA_VER}"
            echo -e "  ${GREEN}✓${NC} (Driver installed on Windows host — no Linux driver needed)"
        else
            echo -e "  ${YELLOW}⚠${NC} No NVIDIA GPU detected in WSL"
            echo -e "  ${YELLOW}⚠${NC} Install NVIDIA CUDA on WSL: https://docs.nvidia.com/cuda/wsl-user-guide/"
        fi
    else
        # Check for ubuntu-drivers-common
        if ! command -v ubuntu-drivers &> /dev/null; then
            echo -e "${CYAN}[2/4]${NC} Installing ubuntu-drivers-common..."
            sudo apt-get install -y ubuntu-drivers-common
            echo -e "  ${GREEN}✓${NC} ubuntu-drivers-common installed"
        else
            echo -e "${CYAN}[2/4]${NC} ${GREEN}✓${NC} ubuntu-drivers-common present"
        fi
    fi

    echo -e "${CYAN}[3/4]${NC} Installing MultiGPU CLI tool..."

    # Install the package
    pip3 install --break-system-packages "$SCRIPT_DIR" 2>/dev/null || \
    pip3 install "$SCRIPT_DIR" 2>/dev/null || \
    python3 -m pip install "$SCRIPT_DIR"

    echo -e "  ${GREEN}✓${NC} MultiGPU CLI installed"

    echo -e "${CYAN}[4/4]${NC} Verifying installation..."

    # Verify
    if command -v multigpu &> /dev/null; then
        echo -e "  ${GREEN}✓${NC} 'multigpu' command is available"
    else
        export PATH="$HOME/.local/bin:$PATH"
        if command -v multigpu &> /dev/null; then
            echo -e "  ${GREEN}✓${NC} 'multigpu' command available at ~/.local/bin/multigpu"
            echo -e "  ${YELLOW}⚠${NC} Add to your PATH: export PATH=\"\$HOME/.local/bin:\$PATH\""
            echo -e "    Add this to ~/.bashrc for persistence"
        else
            echo -e "  ${YELLOW}⚠${NC} 'multigpu' not in PATH, but installed. Try: python3 -m multigpu.cli"
        fi
    fi

    echo ""
    echo -e "${GREEN}${BOLD}Installation complete!${NC}"
    echo ""
    if [ "$IS_WSL" = true ]; then
        echo -e "  ${BOLD}Quick Start (WSL):${NC}"
        echo -e "    ${CYAN}multigpu${NC}              Show all commands"
        echo -e "    ${CYAN}multigpu detect${NC}       Detect GPUs via WSL"
        echo -e "    ${CYAN}multigpu vllm${NC}         Optimize vLLM for your GPUs"
        echo -e "    ${CYAN}multigpu docker run${NC}   Run vLLM in Docker (via WSL)"
        echo -e "    ${CYAN}multigpu status${NC}       Full system status"
    else
        echo -e "  ${BOLD}Quick Start:${NC}"
        echo -e "    ${CYAN}multigpu${NC}              Show all commands"
        echo -e "    ${CYAN}multigpu detect${NC}       Detect all GPUs"
        echo -e "    ${CYAN}multigpu drivers${NC}      List & install drivers"
        echo -e "    ${CYAN}multigpu vllm${NC}         Optimize vLLM for your GPUs"
        echo -e "    ${CYAN}multigpu docker run${NC}   Run vLLM in Docker"
        echo -e "    ${CYAN}multigpu api${NC}          Manage API & tunnels"
        echo -e "    ${CYAN}multigpu status${NC}       Full system status"
    fi
    echo ""

else
    echo -e "${RED}✗ Unsupported platform.${NC}"
    echo -e "  This installer supports macOS, Ubuntu/Debian Linux, and WSL."
    echo -e "  For Windows, use: ${CYAN}install.ps1${NC} (PowerShell)"
    exit 1
fi

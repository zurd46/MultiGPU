#!/bin/bash
# ============================================
# MultiGPU - Installation Script for Ubuntu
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
echo -e "  ${BOLD}GPU Driver Manager & vLLM Multi-GPU Optimizer - Installer${NC}"
echo ""

# Check Ubuntu
if ! command -v apt-get &> /dev/null; then
    echo -e "${RED}✗ This installer requires Ubuntu/Debian (apt-get not found)${NC}"
    exit 1
fi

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

# Check for ubuntu-drivers-common
if ! command -v ubuntu-drivers &> /dev/null; then
    echo -e "${CYAN}[2/4]${NC} Installing ubuntu-drivers-common..."
    sudo apt-get install -y ubuntu-drivers-common
    echo -e "  ${GREEN}✓${NC} ubuntu-drivers-common installed"
else
    echo -e "${CYAN}[2/4]${NC} ${GREEN}✓${NC} ubuntu-drivers-common present"
fi

echo -e "${CYAN}[3/4]${NC} Installing MultiGPU CLI tool..."

# Get the directory where this script lives
SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"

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
    # Try adding local bin to PATH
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
echo -e "  ${BOLD}Quick Start:${NC}"
echo -e "    ${CYAN}multigpu${NC}              Show all commands"
echo -e "    ${CYAN}multigpu detect${NC}       Detect all GPUs"
echo -e "    ${CYAN}multigpu drivers${NC}      List & install drivers"
echo -e "    ${CYAN}multigpu vllm${NC}         Optimize vLLM for your GPUs"
echo -e "    ${CYAN}multigpu docker run${NC}   Run vLLM in Docker"
echo -e "    ${CYAN}multigpu api${NC}          Manage API & tunnels"
echo -e "    ${CYAN}multigpu status${NC}       Full system status"
echo ""

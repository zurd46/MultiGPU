# ============================================
# MultiGPU - Windows Installation Script (PowerShell)
# Supports: Windows 10/11 with NVIDIA GPUs (native or via WSL)
# ============================================

$ErrorActionPreference = "Stop"

Write-Host ""
Write-Host "  ███╗   ███╗██╗   ██╗██╗  ████████╗██╗ ██████╗ ██████╗ ██╗   ██╗" -ForegroundColor Cyan
Write-Host "  ████╗ ████║██║   ██║██║  ╚══██╔══╝██║██╔════╝ ██╔══██╗██║   ██║" -ForegroundColor Cyan
Write-Host "  ██╔████╔██║██║   ██║██║     ██║   ██║██║  ███╗██████╔╝██║   ██║" -ForegroundColor Cyan
Write-Host "  ██║╚██╔╝██║██║   ██║██║     ██║   ██║██║   ██║██╔═══╝ ██║   ██║" -ForegroundColor Cyan
Write-Host "  ██║ ╚═╝ ██║╚██████╔╝███████╗██║   ██║╚██████╔╝██║     ╚██████╔╝" -ForegroundColor Cyan
Write-Host "  ╚═╝     ╚═╝ ╚═════╝ ╚══════╝╚═╝   ╚═╝ ╚═════╝ ╚═╝      ╚═════╝" -ForegroundColor Cyan
Write-Host ""
Write-Host "  GPU Driver Manager & Inference Optimizer - Windows Installer" -ForegroundColor White
Write-Host ""

$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path

# ──────────────────────────────────────────
# Detect Windows environment
# ──────────────────────────────────────────
Write-Host "  Platform: Windows $( [System.Environment]::OSVersion.Version )" -ForegroundColor Cyan
Write-Host ""

# ── Step 1: Check Python ──
Write-Host "[1/5] Checking Python..." -ForegroundColor Cyan

$pythonCmd = $null
foreach ($cmd in @("python3", "python")) {
    try {
        $ver = & $cmd --version 2>&1
        if ($ver -match "Python 3") {
            $pythonCmd = $cmd
            Write-Host "  ✓ $ver" -ForegroundColor Green
            break
        }
    } catch {}
}

if (-not $pythonCmd) {
    Write-Host "  ⚠ Python 3 not found" -ForegroundColor Yellow
    Write-Host "  Installing Python via winget..." -ForegroundColor Yellow
    try {
        winget install Python.Python.3.12 --accept-source-agreements --accept-package-agreements
        $pythonCmd = "python"
        Write-Host "  ✓ Python installed" -ForegroundColor Green
    } catch {
        Write-Host "  ✗ Could not install Python automatically." -ForegroundColor Red
        Write-Host "    Download from: https://www.python.org/downloads/" -ForegroundColor Red
        exit 1
    }
}

# ── Step 2: Check pip ──
Write-Host "[2/5] Checking pip..." -ForegroundColor Cyan

try {
    & $pythonCmd -m pip --version | Out-Null
    Write-Host "  ✓ pip available" -ForegroundColor Green
} catch {
    Write-Host "  Installing pip..." -ForegroundColor Yellow
    & $pythonCmd -m ensurepip --upgrade
    Write-Host "  ✓ pip installed" -ForegroundColor Green
}

# ── Step 3: Check NVIDIA GPU ──
Write-Host "[3/5] Checking GPU support..." -ForegroundColor Cyan

$nvidiaFound = $false
try {
    $nvidiaOut = & nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader 2>&1
    if ($nvidiaOut) {
        $nvidiaFound = $true
        foreach ($line in $nvidiaOut) {
            Write-Host "  ✓ NVIDIA GPU: $line" -ForegroundColor Green
        }
    }
} catch {}

if (-not $nvidiaFound) {
    Write-Host "  ⚠ No NVIDIA GPU detected via nvidia-smi" -ForegroundColor Yellow
    Write-Host "    Install NVIDIA drivers: https://www.nvidia.com/drivers" -ForegroundColor Yellow
}

# Check for WSL
$wslInstalled = $false
try {
    $wslOut = & wsl --list --quiet 2>&1
    if ($wslOut) {
        $wslInstalled = $true
        Write-Host "  ✓ WSL installed" -ForegroundColor Green
    }
} catch {}

if ($wslInstalled) {
    Write-Host "    Tip: For Linux-based vLLM with GPU, use WSL: wsl -d Ubuntu" -ForegroundColor DarkGray
}

# ── Step 4: Install MultiGPU ──
Write-Host "[4/5] Installing MultiGPU CLI..." -ForegroundColor Cyan

try {
    & $pythonCmd -m pip install $ScriptDir 2>&1 | Out-Null
    Write-Host "  ✓ MultiGPU CLI installed" -ForegroundColor Green
} catch {
    Write-Host "  ⚠ Standard install failed, trying with --user..." -ForegroundColor Yellow
    & $pythonCmd -m pip install --user $ScriptDir
    Write-Host "  ✓ MultiGPU CLI installed (user scope)" -ForegroundColor Green
}

# ── Step 5: Verify ──
Write-Host "[5/5] Verifying installation..." -ForegroundColor Cyan

$multigpuFound = $false
try {
    $ver = & multigpu --version 2>&1
    if ($ver) {
        Write-Host "  ✓ 'multigpu' command available: $ver" -ForegroundColor Green
        $multigpuFound = $true
    }
} catch {}

if (-not $multigpuFound) {
    # Check common install locations
    $userScripts = "$env:APPDATA\Python\Python3*\Scripts\multigpu*"
    if (Test-Path $userScripts) {
        Write-Host "  ✓ multigpu installed in user Scripts directory" -ForegroundColor Green
        Write-Host "  ⚠ Add to PATH: $env:APPDATA\Python\Python3X\Scripts" -ForegroundColor Yellow
    } else {
        Write-Host "  ⚠ 'multigpu' not in PATH. Run via: python -m multigpu.cli" -ForegroundColor Yellow
    }
}

# ── Done ──
Write-Host ""
Write-Host "  Installation complete!" -ForegroundColor Green
Write-Host ""
Write-Host "  Quick Start (Windows):" -ForegroundColor White
Write-Host "    multigpu              Show system dashboard" -ForegroundColor Cyan
Write-Host "    multigpu detect       Detect GPUs" -ForegroundColor Cyan
Write-Host "    multigpu vllm         Configure vLLM inference" -ForegroundColor Cyan
Write-Host "    multigpu status       Full system status" -ForegroundColor Cyan
Write-Host ""
Write-Host "  For vLLM with GPU:" -ForegroundColor White
Write-Host "    Use WSL:  wsl -d Ubuntu" -ForegroundColor Cyan
Write-Host "    Then:     multigpu docker run <model>" -ForegroundColor Cyan
Write-Host ""
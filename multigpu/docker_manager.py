"""Docker management for vLLM / MLX with multi-GPU support.

On Linux: Docker with NVIDIA Container Toolkit or ROCm for GPU passthrough.
On Windows/WSL: Docker Desktop with GPU passthrough (NVIDIA CUDA on WSL).
On macOS: Docker has no GPU passthrough. For Apple Silicon, use native MLX-LM instead.
"""

from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from .gpu_detect import GPUInfo, _run
from .platform_utils import IS_MACOS, IS_LINUX, IS_WINDOWS, IS_WSL


VLLM_DOCKER_IMAGE = "vllm/vllm-openai:latest"


@dataclass
class DockerConfig:
    """Docker container configuration for vLLM."""

    image: str = VLLM_DOCKER_IMAGE
    container_name: str = "multigpu-vllm"
    gpus: str = "all"  # "all" or specific GPU IDs like "0,1"
    port: int = 8000
    host_port: int = 8000
    model: str = ""
    huggingface_token: str = ""
    shm_size: str = "16g"
    volumes: list[str] = field(default_factory=lambda: [])
    extra_env: dict[str, str] = field(default_factory=dict)
    vllm_args: list[str] = field(default_factory=list)
    restart_policy: str = "unless-stopped"
    runtime: str = "nvidia"  # "nvidia" for NVIDIA, "rocm" for AMD, "metal" for Apple


def is_docker_installed() -> bool:
    """Check if Docker is installed."""
    return bool(_run(["docker", "--version"]))


def is_nvidia_docker_installed() -> bool:
    """Check if NVIDIA Container Toolkit is installed."""
    return bool(_run(["nvidia-container-cli", "--version"])) or \
        bool(_run(["docker", "info"]).find("nvidia") >= 0)


def install_nvidia_container_toolkit() -> tuple[bool, str]:
    """Install NVIDIA Container Toolkit for Docker GPU support."""
    commands = [
        ["sudo", "bash", "-c",
         "curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey | "
         "gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg"],
        ["sudo", "bash", "-c",
         'curl -s -L https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list | '
         'sed "s#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g" | '
         'tee /etc/apt/sources.list.d/nvidia-container-toolkit.list'],
        ["sudo", "apt-get", "update", "-qq"],
        ["sudo", "apt-get", "install", "-y", "nvidia-container-toolkit"],
        ["sudo", "nvidia-ctk", "runtime", "configure", "--runtime=docker"],
        ["sudo", "systemctl", "restart", "docker"],
    ]
    for cmd in commands:
        try:
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
            if result.returncode != 0:
                return False, f"Failed at step: {' '.join(cmd[:3])}...\n{result.stderr}"
        except (subprocess.SubprocessError, FileNotFoundError) as e:
            return False, str(e)

    return True, "NVIDIA Container Toolkit installed and Docker configured"


def build_docker_run_command(config: DockerConfig) -> list[str]:
    """Build docker run command for vLLM."""
    cmd = [
        "docker", "run",
        "-d",
        "--name", config.container_name,
        "--restart", config.restart_policy,
        "--shm-size", config.shm_size,
        "-p", f"{config.host_port}:{config.port}",
    ]

    # GPU configuration
    if config.runtime == "nvidia":
        if config.gpus == "all":
            cmd.extend(["--gpus", "all"])
        else:
            cmd.extend(["--gpus", f'"device={config.gpus}"'])
    elif config.runtime == "rocm":
        cmd.extend(["--device", "/dev/kfd", "--device", "/dev/dri"])
        cmd.extend(["--group-add", "video"])

    # Environment variables
    if config.huggingface_token:
        cmd.extend(["-e", f"HUGGING_FACE_HUB_TOKEN={config.huggingface_token}"])

    for key, val in config.extra_env.items():
        cmd.extend(["-e", f"{key}={val}"])

    # Volumes
    # Always mount HuggingFace cache
    hf_cache = Path.home() / ".cache" / "huggingface"
    cmd.extend(["-v", f"{hf_cache}:/root/.cache/huggingface"])

    for vol in config.volumes:
        cmd.extend(["-v", vol])

    # Image
    cmd.append(config.image)

    # vLLM arguments
    if config.model:
        cmd.extend(["--model", config.model])
    cmd.extend(["--port", str(config.port)])
    cmd.extend(config.vllm_args)

    return cmd


def run_vllm_container(config: DockerConfig) -> tuple[bool, str]:
    """Start a vLLM Docker container."""
    # Stop existing container if running
    _run(["docker", "rm", "-f", config.container_name])

    cmd = build_docker_run_command(config)
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
        if result.returncode == 0:
            container_id = result.stdout.strip()[:12]
            return True, f"Container started: {container_id} ({config.container_name})"
        return False, f"Failed to start container:\n{result.stderr}"
    except (subprocess.SubprocessError, FileNotFoundError) as e:
        return False, str(e)


def stop_vllm_container(name: str = "multigpu-vllm") -> tuple[bool, str]:
    """Stop and remove a vLLM container."""
    out = _run(["docker", "rm", "-f", name])
    if out:
        return True, f"Container '{name}' stopped and removed"
    return False, f"Container '{name}' not found or already stopped"


def get_container_status(name: str = "multigpu-vllm") -> Optional[dict]:
    """Get status of a running container."""
    out = _run(["docker", "inspect", name])
    if out:
        try:
            data = json.loads(out)
            if data:
                state = data[0].get("State", {})
                return {
                    "running": state.get("Running", False),
                    "status": state.get("Status", "unknown"),
                    "started_at": state.get("StartedAt", ""),
                    "pid": state.get("Pid", 0),
                }
        except (json.JSONDecodeError, IndexError):
            pass
    return None


def get_container_logs(name: str = "multigpu-vllm", lines: int = 50) -> str:
    """Get container logs."""
    return _run(["docker", "logs", "--tail", str(lines), name])


def pull_vllm_image(image: str = VLLM_DOCKER_IMAGE) -> tuple[bool, str]:
    """Pull the vLLM Docker image."""
    try:
        result = subprocess.run(
            ["docker", "pull", image],
            capture_output=True, text=True, timeout=600,
        )
        if result.returncode == 0:
            return True, f"Successfully pulled {image}"
        return False, f"Failed to pull image:\n{result.stderr}"
    except (subprocess.SubprocessError, FileNotFoundError) as e:
        return False, str(e)


def can_use_gpu_docker() -> bool:
    """Check if Docker GPU passthrough is available."""
    if IS_MACOS:
        return False  # macOS Docker has no GPU passthrough
    if IS_WSL:
        # WSL2: need nvidia-smi + Docker Desktop
        return is_docker_installed() and bool(_run(["nvidia-smi"]))
    if IS_WINDOWS:
        # Docker Desktop for Windows with WSL2 backend
        return is_docker_installed() and bool(_run(["nvidia-smi"]))
    # Linux: need nvidia-container-toolkit or ROCm
    return is_docker_installed() and (is_nvidia_docker_installed() or
                                       _run(["docker", "info"]).find("runc") >= 0)


def generate_mlx_launchd_plist(model: str, port: int = 8000) -> str:
    """Generate a macOS launchd plist for running MLX-LM as a service."""
    label = "com.multigpu.mlx-server"
    return f"""<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN"
  "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>Label</key>
    <string>{label}</string>
    <key>ProgramArguments</key>
    <array>
        <string>/usr/bin/env</string>
        <string>mlx_lm.server</string>
        <string>--model</string>
        <string>{model}</string>
        <string>--port</string>
        <string>{port}</string>
    </array>
    <key>RunAtLoad</key>
    <true/>
    <key>KeepAlive</key>
    <true/>
    <key>StandardOutPath</key>
    <string>/tmp/mlx-server.log</string>
    <key>StandardErrorPath</key>
    <string>/tmp/mlx-server.err</string>
    <key>EnvironmentVariables</key>
    <dict>
        <key>MLX_USE_METAL</key>
        <string>1</string>
    </dict>
</dict>
</plist>
"""


def start_mlx_server(model: str, port: int = 8000) -> tuple[bool, str]:
    """Start MLX-LM server natively on macOS (no Docker needed)."""
    # Check mlx_lm is installed
    check = _run(["python3", "-c", "import mlx_lm"])
    if check is None or "Error" in (check or ""):
        # Try to install
        result = subprocess.run(
            ["python3", "-m", "pip", "install", "mlx-lm"],
            capture_output=True, text=True, timeout=300,
        )
        if result.returncode != 0:
            return False, "MLX-LM not installed and auto-install failed. Run: pip install mlx-lm"

    # Start the server in background
    try:
        process = subprocess.Popen(
            ["python3", "-m", "mlx_lm.server",
             "--model", model,
             "--port", str(port)],
            stdout=open("/tmp/mlx-server.log", "w"),
            stderr=open("/tmp/mlx-server.err", "w"),
            env={**dict(__import__("os").environ), "MLX_USE_METAL": "1"},
        )
        return True, (
            f"MLX-LM server started (PID: {process.pid})\n"
            f"  Model: {model}\n"
            f"  API: http://localhost:{port}/v1\n"
            f"  Logs: /tmp/mlx-server.log"
        )
    except Exception as e:
        return False, f"Failed to start MLX-LM server: {e}"


def stop_mlx_server() -> tuple[bool, str]:
    """Stop the running MLX-LM server."""
    from .platform_utils import kill_process_by_pattern
    kill_process_by_pattern("mlx_lm.server")
    return True, "MLX-LM server stopped"


def get_mlx_server_status() -> Optional[dict]:
    """Check if MLX-LM server is running."""
    from .platform_utils import find_processes
    pids = find_processes("mlx_lm.server")
    if pids:
        # Try health check
        health = _run(["curl", "-s", f"http://localhost:8000/v1/models"])
        return {
            "running": True,
            "status": "running",
            "pids": pids,
            "backend": "mlx",
            "health": health or "",
        }
    return None


def generate_docker_compose(config: DockerConfig, api_key: str = "") -> str:
    """Generate a docker-compose.yml for vLLM."""
    env_lines = ""
    if config.huggingface_token:
        env_lines += f"      - HUGGING_FACE_HUB_TOKEN={config.huggingface_token}\n"
    if api_key:
        env_lines += f"      - VLLM_API_KEY={api_key}\n"
    for k, v in config.extra_env.items():
        env_lines += f"      - {k}={v}\n"

    vllm_cmd = f"--model {config.model} --port {config.port}"
    if config.vllm_args:
        vllm_cmd += " " + " ".join(config.vllm_args)

    gpu_section = ""
    if config.runtime == "nvidia":
        gpu_section = """    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              count: all
              capabilities: [gpu]"""
    elif config.runtime == "rocm":
        gpu_section = """    devices:
      - /dev/kfd:/dev/kfd
      - /dev/dri:/dev/dri"""

    hf_cache = Path.home() / ".cache" / "huggingface"

    return f"""# Generated by MultiGPU CLI Tool
version: "3.8"

services:
  vllm:
    image: {config.image}
    container_name: {config.container_name}
    restart: {config.restart_policy}
    ports:
      - "{config.host_port}:{config.port}"
    shm_size: "{config.shm_size}"
    environment:
{env_lines}    volumes:
      - {hf_cache}:/root/.cache/huggingface
    command: {vllm_cmd}
{gpu_section}
"""

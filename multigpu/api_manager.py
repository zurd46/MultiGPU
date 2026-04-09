"""vLLM / MLX-LM API endpoint management with authentication and ngrok tunnels.

Supports Linux, macOS, Windows, and WSL.
"""

from __future__ import annotations

import hashlib
import json
import os
import secrets
import signal
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from .gpu_detect import _run
from .platform_utils import IS_MACOS, IS_LINUX, IS_WINDOWS, IS_WSL, kill_process_by_pattern, find_processes

CONFIG_DIR = Path.home() / ".config" / "multigpu"
CONFIG_FILE = CONFIG_DIR / "api_config.json"
NGROK_CONFIG_FILE = CONFIG_DIR / "ngrok.json"


@dataclass
class APIConfig:
    """vLLM API server configuration."""

    host: str = "0.0.0.0"
    port: int = 8000
    api_key: str = ""
    auth_method: str = "none"  # "none", "api-key", "bearer"
    allowed_origins: list[str] = field(default_factory=lambda: ["*"])
    rate_limit_rpm: int = 0  # 0 = no limit
    ssl_cert: str = ""
    ssl_key: str = ""
    model: str = ""
    extra_args: list[str] = field(default_factory=list)

    def save(self) -> None:
        CONFIG_DIR.mkdir(parents=True, exist_ok=True)
        CONFIG_FILE.write_text(json.dumps(self.__dict__, indent=2))

    @classmethod
    def load(cls) -> "APIConfig":
        if CONFIG_FILE.exists():
            try:
                data = json.loads(CONFIG_FILE.read_text())
                config = cls()
                for k, v in data.items():
                    if hasattr(config, k):
                        setattr(config, k, v)
                return config
            except (json.JSONDecodeError, OSError):
                pass
        return cls()


@dataclass
class NgrokTunnel:
    """Ngrok tunnel configuration."""

    authtoken: str = ""
    domain: str = ""
    region: str = "us"
    port: int = 8000
    tunnel_type: str = "http"  # "http", "tcp"
    basic_auth: str = ""  # "user:password"
    ip_whitelist: list[str] = field(default_factory=list)

    def save(self) -> None:
        CONFIG_DIR.mkdir(parents=True, exist_ok=True)
        NGROK_CONFIG_FILE.write_text(json.dumps(self.__dict__, indent=2))

    @classmethod
    def load(cls) -> "NgrokTunnel":
        if NGROK_CONFIG_FILE.exists():
            try:
                data = json.loads(NGROK_CONFIG_FILE.read_text())
                tunnel = cls()
                for k, v in data.items():
                    if hasattr(tunnel, k):
                        setattr(tunnel, k, v)
                return tunnel
            except (json.JSONDecodeError, OSError):
                pass
        return cls()


def generate_api_key() -> str:
    """Generate a secure random API key."""
    return f"mgpu-{secrets.token_urlsafe(32)}"


def hash_api_key(key: str) -> str:
    """Hash an API key for secure storage."""
    return hashlib.sha256(key.encode()).hexdigest()


def is_ngrok_installed() -> bool:
    """Check if ngrok is installed."""
    import shutil
    return bool(shutil.which("ngrok"))


def install_ngrok() -> tuple[bool, str]:
    """Install ngrok on the current platform."""
    if IS_WINDOWS:
        # Windows: try Chocolatey first, then winget
        import shutil
        if shutil.which("choco"):
            result = subprocess.run(
                ["choco", "install", "ngrok", "-y"],
                capture_output=True, text=True, timeout=120,
            )
            if result.returncode == 0:
                return True, "ngrok installed via Chocolatey"
        if shutil.which("winget"):
            result = subprocess.run(
                ["winget", "install", "ngrok.ngrok", "--accept-source-agreements", "--accept-package-agreements"],
                capture_output=True, text=True, timeout=120,
            )
            if result.returncode == 0:
                return True, "ngrok installed via winget"
        return False, "Install ngrok manually from https://ngrok.com/download or use choco/winget"

    if IS_MACOS:
        # macOS: try Homebrew first
        import shutil
        if shutil.which("brew"):
            result = subprocess.run(
                ["brew", "install", "ngrok/ngrok/ngrok"],
                capture_output=True, text=True, timeout=120,
            )
            if result.returncode == 0:
                return True, "ngrok installed via Homebrew"
        # Fallback: download binary
        try:
            subprocess.run(
                ["curl", "-sSL",
                 "https://bin.equinox.io/c/bNyj1mQVY4c/ngrok-v3-stable-darwin-arm64.zip",
                 "-o", "/tmp/ngrok.zip"],
                capture_output=True, text=True, timeout=60,
            )
            subprocess.run(
                ["unzip", "-o", "/tmp/ngrok.zip", "-d", "/usr/local/bin/"],
                capture_output=True, text=True, timeout=30,
            )
            return True, "ngrok installed (macOS ARM64 binary)"
        except (subprocess.SubprocessError, FileNotFoundError) as e:
            return False, f"Failed to install ngrok: {e}"

    # Linux (Ubuntu/Debian)
    commands = [
        ["sudo", "bash", "-c",
         "curl -sSL https://ngrok-agent.s3.amazonaws.com/ngrok.asc | "
         "tee /etc/apt/trusted.gpg.d/ngrok.asc >/dev/null"],
        ["sudo", "bash", "-c",
         'echo "deb https://ngrok-agent.s3.amazonaws.com buster main" | '
         "tee /etc/apt/sources.list.d/ngrok.list"],
        ["sudo", "apt-get", "update", "-qq"],
        ["sudo", "apt-get", "install", "-y", "ngrok"],
    ]
    for cmd in commands:
        try:
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
            if result.returncode != 0:
                return False, f"Failed at: {' '.join(cmd)}\n{result.stderr}"
        except (subprocess.SubprocessError, FileNotFoundError) as e:
            return False, str(e)

    return True, "ngrok installed successfully"


def setup_ngrok_authtoken(token: str) -> tuple[bool, str]:
    """Configure ngrok with an authtoken."""
    try:
        result = subprocess.run(
            ["ngrok", "config", "add-authtoken", token],
            capture_output=True, text=True, timeout=15,
        )
        if result.returncode == 0:
            return True, "ngrok authtoken configured"
        return False, result.stderr
    except (subprocess.SubprocessError, FileNotFoundError) as e:
        return False, str(e)


def start_ngrok_tunnel(tunnel: NgrokTunnel) -> tuple[bool, str]:
    """Start an ngrok tunnel to the vLLM API."""
    cmd = ["ngrok", tunnel.tunnel_type, str(tunnel.port)]

    if tunnel.region:
        cmd.extend(["--region", tunnel.region])
    if tunnel.domain:
        cmd.extend(["--domain", tunnel.domain])
    if tunnel.basic_auth:
        cmd.extend(["--basic-auth", tunnel.basic_auth])
    for ip in tunnel.ip_whitelist:
        cmd.extend(["--cidr-allow", ip])

    cmd.append("--log=stdout")

    try:
        process = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        # Wait a moment for tunnel to establish
        time.sleep(3)

        if process.poll() is not None:
            stderr = process.stderr.read() if process.stderr else ""
            return False, f"ngrok exited: {stderr}"

        # Try to get the tunnel URL from ngrok API
        url = _get_ngrok_url()
        if url:
            return True, f"Tunnel active: {url} → localhost:{tunnel.port}"
        return True, f"Tunnel starting on port {tunnel.port} (PID: {process.pid})"

    except FileNotFoundError:
        return False, "ngrok not found. Install with: multigpu api ngrok-install"
    except Exception as e:
        return False, str(e)


def stop_ngrok_tunnels() -> tuple[bool, str]:
    """Stop all running ngrok tunnels."""
    kill_process_by_pattern("ngrok")
    return True, "All ngrok tunnels stopped"


def _get_ngrok_url() -> str:
    """Get the public URL of the running ngrok tunnel."""
    out = _run(["curl", "-s", "http://localhost:4040/api/tunnels"])
    if out:
        try:
            data = json.loads(out)
            tunnels = data.get("tunnels", [])
            if tunnels:
                return tunnels[0].get("public_url", "")
        except json.JSONDecodeError:
            pass
    return ""


def get_ngrok_status() -> dict:
    """Get status of running ngrok tunnels."""
    out = _run(["curl", "-s", "http://localhost:4040/api/tunnels"])
    if out:
        try:
            return json.loads(out)
        except json.JSONDecodeError:
            pass
    return {}


def build_vllm_serve_command(api_config: APIConfig, vllm_args: list[str]) -> list[str]:
    """Build the complete vLLM serve command with API security."""
    cmd = ["python", "-m", "vllm.entrypoints.openai.api_server"]

    if api_config.model:
        cmd.extend(["--model", api_config.model])
    cmd.extend(["--host", api_config.host])
    cmd.extend(["--port", str(api_config.port)])

    if api_config.api_key and api_config.auth_method in ("api-key", "bearer"):
        cmd.extend(["--api-key", api_config.api_key])

    if api_config.allowed_origins != ["*"]:
        for origin in api_config.allowed_origins:
            cmd.extend(["--allowed-origins", origin])

    if api_config.ssl_cert and api_config.ssl_key:
        cmd.extend(["--ssl-certfile", api_config.ssl_cert])
        cmd.extend(["--ssl-keyfile", api_config.ssl_key])

    cmd.extend(vllm_args)
    cmd.extend(api_config.extra_args)

    return cmd


def is_vllm_running() -> Optional[dict]:
    """Check if vLLM server is running and return info."""
    out = _run(["curl", "-s", "http://localhost:8000/health"])
    if out:
        return {"status": "running", "health": out}

    # Check for process (cross-platform)
    pids = find_processes("vllm.entrypoints")
    if pids:
        return {"status": "running", "pids": pids}

    return None


def stop_vllm_server() -> tuple[bool, str]:
    """Stop the running vLLM server."""
    kill_process_by_pattern("vllm.entrypoints")
    return True, "vLLM server stop signal sent"

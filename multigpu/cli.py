"""MultiGPU CLI - GPU Driver Manager & vLLM Optimizer for Ubuntu.

Usage:
    multigpu detect          Detect and display all GPUs
    multigpu drivers         List & install GPU drivers
    multigpu vllm            Configure & optimize vLLM
    multigpu api             Manage vLLM API endpoints
    multigpu docker          Run vLLM in Docker with GPUs
    multigpu optimize        Apply system optimizations
    multigpu status          Show full system status
"""

from __future__ import annotations

import sys

import click
from rich.console import Console
from rich.panel import Panel
from rich import box

from . import __version__

console = Console()


# ──────────────────────────────────────────────
# Main CLI Group
# ──────────────────────────────────────────────
@click.group(invoke_without_command=True)
@click.version_option(__version__, prog_name="multigpu")
@click.pass_context
def main(ctx: click.Context) -> None:
    """MultiGPU - GPU Driver Manager & vLLM Optimizer for Ubuntu."""
    if ctx.invoked_subcommand is None:
        from .ui import print_banner
        print_banner()
        console.print(Panel(
            "[bold]Available Commands:[/bold]\n\n"
            "  [cyan]detect[/cyan]      Detect and display all GPUs\n"
            "  [cyan]drivers[/cyan]     List & install GPU drivers\n"
            "  [cyan]vllm[/cyan]        Configure & optimize vLLM for multi-GPU\n"
            "  [cyan]api[/cyan]         Manage vLLM API (auth, ngrok tunnels)\n"
            "  [cyan]docker[/cyan]      Run vLLM in Docker with all GPUs\n"
            "  [cyan]optimize[/cyan]    Apply system optimizations\n"
            "  [cyan]status[/cyan]      Show full system & GPU status\n\n"
            "[dim]Run [bold]multigpu <command> --help[/bold] for details[/dim]",
            title="[bold cyan]◆ MultiGPU CLI[/bold cyan]",
            subtitle=f"[dim]v{__version__}[/dim]",
            border_style="cyan",
            padding=(1, 3),
        ))


# ──────────────────────────────────────────────
# DETECT Command
# ──────────────────────────────────────────────
@main.command()
@click.option("--json", "as_json", is_flag=True, help="Output as JSON")
def detect(as_json: bool) -> None:
    """Detect and display all GPUs in the system."""
    from .gpu_detect import detect_gpus
    from .ui import print_banner, print_gpu_table

    print_banner(small=True)

    with console.status("[bold cyan]Scanning for GPUs...[/bold cyan]"):
        gpus = detect_gpus()

    if as_json:
        import json
        from dataclasses import asdict
        console.print_json(json.dumps([asdict(g) for g in gpus], indent=2))
    else:
        print_gpu_table(gpus)
        console.print(f"\n  [dim]Found [bold]{len(gpus)}[/bold] GPU(s)[/dim]\n")


# ──────────────────────────────────────────────
# DRIVERS Command Group
# ──────────────────────────────────────────────
@main.group(invoke_without_command=True)
@click.pass_context
def drivers(ctx: click.Context) -> None:
    """List and install GPU drivers."""
    if ctx.invoked_subcommand is None:
        ctx.invoke(drivers_list)


@drivers.command("list")
def drivers_list() -> None:
    """List available drivers for all detected GPUs."""
    from .gpu_detect import detect_gpus
    from .drivers import list_drivers_for_gpu
    from .ui import print_banner, print_gpu_table, print_driver_table

    print_banner(small=True)

    with console.status("[bold cyan]Detecting GPUs...[/bold cyan]"):
        gpus = detect_gpus()

    print_gpu_table(gpus)
    console.print()

    for gpu in gpus:
        console.print(f"  [bold]Drivers for GPU {gpu.index}: {gpu.model}[/bold]")
        with console.status(f"[cyan]Searching drivers for {gpu.vendor}...[/cyan]"):
            drv = list_drivers_for_gpu(gpu)
        print_driver_table(drv)
        console.print()


@drivers.command("install")
@click.argument("package", required=False)
@click.option("--auto", is_flag=True, help="Auto-install recommended driver")
@click.option("--gpu", type=int, help="GPU index to install driver for")
def drivers_install(package: str | None, auto: bool, gpu: int | None) -> None:
    """Install a GPU driver."""
    from .gpu_detect import detect_gpus
    from .drivers import (
        install_driver,
        install_nvidia_driver_auto,
        list_drivers_for_gpu,
    )
    from .ui import (
        print_banner,
        print_driver_table,
        print_success,
        print_error,
        confirm,
    )

    print_banner(small=True)

    if auto:
        console.print("  [cyan]Auto-installing recommended NVIDIA driver...[/cyan]")
        if confirm("This will install the recommended NVIDIA driver. Continue?"):
            with console.status("[cyan]Installing...[/cyan]"):
                ok, msg = install_nvidia_driver_auto()
            if ok:
                print_success(msg)
                console.print("  [yellow]⚠ Reboot required to activate the new driver[/yellow]")
            else:
                print_error(msg)
        return

    with console.status("[cyan]Detecting GPUs...[/cyan]"):
        gpus = detect_gpus()

    if not gpus:
        print_error("No GPUs detected")
        return

    target_gpu = gpus[gpu] if gpu is not None and gpu < len(gpus) else gpus[0]
    drv = list_drivers_for_gpu(target_gpu)

    if not drv:
        print_error(f"No drivers found for {target_gpu.model}")
        return

    if package:
        # Install specific package
        match = next((d for d in drv if d.package == package), None)
        if not match:
            print_error(f"Driver package '{package}' not found")
            print_driver_table(drv)
            return
        if confirm(f"Install {match.package} v{match.version}?"):
            with console.status(f"[cyan]Installing {match.package}...[/cyan]"):
                ok, msg = install_driver(match, auto_yes=True)
            if ok:
                print_success(msg)
            else:
                print_error(msg)
    else:
        # Interactive selection
        print_driver_table(drv)
        console.print()
        choice = console.input("  Select driver number to install (or 'q' to quit): ").strip()
        if choice.lower() == "q":
            return
        try:
            idx = int(choice)
            if 0 <= idx < len(drv):
                selected = drv[idx]
                if confirm(f"Install {selected.package} v{selected.version}?"):
                    with console.status(f"[cyan]Installing {selected.package}...[/cyan]"):
                        ok, msg = install_driver(selected, auto_yes=True)
                    if ok:
                        print_success(msg)
                        console.print("  [yellow]⚠ Reboot may be required[/yellow]")
                    else:
                        print_error(msg)
            else:
                print_error("Invalid selection")
        except ValueError:
            print_error("Invalid input")


# ──────────────────────────────────────────────
# VLLM Command Group
# ──────────────────────────────────────────────
@main.group(invoke_without_command=True)
@click.pass_context
def vllm(ctx: click.Context) -> None:
    """Configure and optimize vLLM for multi-GPU inference."""
    if ctx.invoked_subcommand is None:
        ctx.invoke(vllm_config)


@vllm.command("config")
def vllm_config() -> None:
    """Show optimal vLLM configuration for your GPUs."""
    from .gpu_detect import detect_gpus
    from .vllm_config import calculate_optimal_config, get_model_size_recommendation
    from .ui import (
        print_banner,
        print_gpu_table,
        print_vllm_config,
        print_model_suggestions,
    )

    print_banner(small=True)

    with console.status("[cyan]Analyzing GPU configuration...[/cyan]"):
        gpus = detect_gpus()
        config = calculate_optimal_config(gpus)

    print_gpu_table(gpus)
    console.print()
    print_vllm_config(config)

    # Model suggestions
    total_vram = sum(g.vram_mb for g in gpus if g.vram_mb)
    if total_vram:
        console.print()
        models = get_model_size_recommendation(total_vram)
        print_model_suggestions(models)


@vllm.command("launch")
@click.argument("model")
@click.option("--port", default=8000, help="API port")
@click.option("--api-key", default="", help="API key for authentication")
def vllm_launch(model: str, port: int, api_key: str) -> None:
    """Generate a vLLM launch command for your GPUs."""
    from .gpu_detect import detect_gpus
    from .vllm_config import calculate_optimal_config
    from .ui import print_banner

    print_banner(small=True)

    with console.status("[cyan]Calculating optimal config...[/cyan]"):
        gpus = detect_gpus()
        config = calculate_optimal_config(gpus)

    cmd = config.to_launch_command(model, port)

    if api_key:
        cmd = f"VLLM_API_KEY={api_key} \\\n  {cmd}"

    console.print(Panel(
        f"[green]{cmd}[/green]",
        title="[bold]vLLM Launch Command[/bold]",
        border_style="green",
        padding=(1, 2),
    ))


@vllm.command("script")
@click.argument("model")
@click.option("--port", default=8000, help="API port")
@click.option("--output", "-o", default="launch_vllm.sh", help="Output script path")
def vllm_script(model: str, port: int, output: str) -> None:
    """Generate a vLLM launch script optimized for your GPUs."""
    from .gpu_detect import detect_gpus
    from .vllm_config import calculate_optimal_config
    from .ui import print_banner, print_success
    import os

    print_banner(small=True)

    with console.status("[cyan]Generating launch script...[/cyan]"):
        gpus = detect_gpus()
        config = calculate_optimal_config(gpus)
        script = config.to_script(model, port)

    with open(output, "w") as f:
        f.write(script)
    os.chmod(output, 0o755)

    print_success(f"Launch script written to: {output}")
    console.print(f"  [dim]Run with: [bold]./{output}[/bold][/dim]")


# ──────────────────────────────────────────────
# API Command Group
# ──────────────────────────────────────────────
@main.group(invoke_without_command=True)
@click.pass_context
def api(ctx: click.Context) -> None:
    """Manage vLLM API endpoints, authentication, and ngrok tunnels."""
    if ctx.invoked_subcommand is None:
        ctx.invoke(api_status)


@api.command("status")
def api_status() -> None:
    """Show API server and tunnel status."""
    from .api_manager import is_vllm_running, get_ngrok_status, APIConfig
    from .ui import print_banner, print_api_status

    print_banner(small=True)
    vllm_st = is_vllm_running()
    ngrok_st = get_ngrok_status()
    print_api_status(vllm_st, ngrok_st)

    config = APIConfig.load()
    if config.api_key:
        console.print(f"  [cyan]Auth Method:[/cyan] {config.auth_method}")
        console.print(f"  [cyan]API Key:[/cyan] {config.api_key[:8]}...{config.api_key[-4:]}")
    else:
        console.print("  [dim]No API key configured[/dim]")


@api.command("set-key")
@click.option("--generate", is_flag=True, help="Generate a random API key")
@click.option("--key", default="", help="Set a specific API key")
@click.option("--method", type=click.Choice(["api-key", "bearer"]), default="api-key",
              help="Authentication method")
def api_set_key(generate: bool, key: str, method: str) -> None:
    """Set or generate an API key for vLLM authentication."""
    from .api_manager import APIConfig, generate_api_key
    from .ui import print_banner, print_success, print_info

    print_banner(small=True)

    config = APIConfig.load()

    if generate:
        config.api_key = generate_api_key()
    elif key:
        config.api_key = key
    else:
        config.api_key = generate_api_key()

    config.auth_method = method
    config.save()

    print_success(f"API key set ({method} authentication)")
    console.print(Panel(
        f"[bold green]{config.api_key}[/bold green]",
        title="[bold]Your API Key[/bold]",
        subtitle="[dim]Save this key - you'll need it for API requests[/dim]",
        border_style="green",
        padding=(1, 2),
    ))
    print_info(f"Usage: curl -H 'Authorization: Bearer {config.api_key}' http://localhost:8000/v1/models")


@api.command("set-cors")
@click.argument("origins", nargs=-1)
def api_set_cors(origins: tuple[str, ...]) -> None:
    """Set allowed CORS origins for the API."""
    from .api_manager import APIConfig
    from .ui import print_banner, print_success

    print_banner(small=True)
    config = APIConfig.load()
    config.allowed_origins = list(origins) if origins else ["*"]
    config.save()
    print_success(f"CORS origins set: {', '.join(config.allowed_origins)}")


@api.command("ngrok-setup")
@click.option("--token", prompt="ngrok authtoken", help="ngrok authentication token")
def api_ngrok_setup(token: str) -> None:
    """Configure ngrok for API tunneling."""
    from .api_manager import (
        is_ngrok_installed,
        install_ngrok,
        setup_ngrok_authtoken,
        NgrokTunnel,
    )
    from .ui import print_banner, print_success, print_error, print_info

    print_banner(small=True)

    if not is_ngrok_installed():
        print_info("ngrok not found, installing...")
        with console.status("[cyan]Installing ngrok...[/cyan]"):
            ok, msg = install_ngrok()
        if not ok:
            print_error(msg)
            return
        print_success("ngrok installed")

    ok, msg = setup_ngrok_authtoken(token)
    if ok:
        tunnel = NgrokTunnel(authtoken=token)
        tunnel.save()
        print_success(msg)
    else:
        print_error(msg)


@api.command("ngrok-start")
@click.option("--port", default=8000, help="Local port to tunnel")
@click.option("--auth", default="", help="Basic auth (user:password)")
@click.option("--region", default="us", help="ngrok region (us, eu, ap, au)")
@click.option("--domain", default="", help="Custom ngrok domain")
def api_ngrok_start(port: int, auth: str, region: str, domain: str) -> None:
    """Start an ngrok tunnel to the vLLM API."""
    from .api_manager import NgrokTunnel, start_ngrok_tunnel
    from .ui import print_banner, print_success, print_error

    print_banner(small=True)

    tunnel = NgrokTunnel.load()
    tunnel.port = port
    tunnel.region = region
    if auth:
        tunnel.basic_auth = auth
    if domain:
        tunnel.domain = domain
    tunnel.save()

    console.print(f"  [cyan]Starting ngrok tunnel to port {port}...[/cyan]")
    ok, msg = start_ngrok_tunnel(tunnel)
    if ok:
        print_success(msg)
    else:
        print_error(msg)


@api.command("ngrok-stop")
def api_ngrok_stop() -> None:
    """Stop all ngrok tunnels."""
    from .api_manager import stop_ngrok_tunnels
    from .ui import print_banner, print_success

    print_banner(small=True)
    ok, msg = stop_ngrok_tunnels()
    print_success(msg)


@api.command("ngrok-install")
def api_ngrok_install() -> None:
    """Install ngrok on this system."""
    from .api_manager import is_ngrok_installed, install_ngrok
    from .ui import print_banner, print_success, print_error, print_info

    print_banner(small=True)

    if is_ngrok_installed():
        print_info("ngrok is already installed")
        return

    with console.status("[cyan]Installing ngrok...[/cyan]"):
        ok, msg = install_ngrok()
    if ok:
        print_success(msg)
    else:
        print_error(msg)


# ──────────────────────────────────────────────
# DOCKER Command Group
# ──────────────────────────────────────────────
@main.group(invoke_without_command=True)
@click.pass_context
def docker(ctx: click.Context) -> None:
    """Run vLLM in Docker containers with GPU passthrough."""
    if ctx.invoked_subcommand is None:
        ctx.invoke(docker_status)


@docker.command("run")
@click.argument("model")
@click.option("--port", default=8000, help="Host port")
@click.option("--gpus", default="all", help="GPU devices (all, or 0,1,...)")
@click.option("--name", default="multigpu-vllm", help="Container name")
@click.option("--hf-token", default="", help="HuggingFace token")
@click.option("--api-key", default="", help="vLLM API key")
@click.option("--shm-size", default="16g", help="Shared memory size")
def docker_run(model: str, port: int, gpus: str, name: str,
               hf_token: str, api_key: str, shm_size: str) -> None:
    """Start vLLM in a Docker container with GPU support."""
    from .gpu_detect import detect_gpus
    from .vllm_config import calculate_optimal_config
    from .docker_manager import (
        DockerConfig,
        is_docker_installed,
        is_nvidia_docker_installed,
        run_vllm_container,
        pull_vllm_image,
    )
    from .ui import print_banner, print_success, print_error, print_warning, confirm

    print_banner(small=True)

    if not is_docker_installed():
        print_error("Docker is not installed. Install with: sudo apt install docker.io")
        return

    if not is_nvidia_docker_installed():
        print_warning("NVIDIA Container Toolkit may not be installed")
        if confirm("Install NVIDIA Container Toolkit?"):
            from .docker_manager import install_nvidia_container_toolkit
            with console.status("[cyan]Installing NVIDIA Container Toolkit...[/cyan]"):
                ok, msg = install_nvidia_container_toolkit()
            if ok:
                print_success(msg)
            else:
                print_error(msg)
                return

    # Get optimal vLLM config
    with console.status("[cyan]Analyzing GPUs...[/cyan]"):
        detected_gpus = detect_gpus()
        vllm_cfg = calculate_optimal_config(detected_gpus)

    docker_cfg = DockerConfig(
        container_name=name,
        gpus=gpus,
        host_port=port,
        model=model,
        huggingface_token=hf_token,
        shm_size=shm_size,
        vllm_args=vllm_cfg.to_cli_args(),
        extra_env=vllm_cfg.to_env_dict(),
    )

    if api_key:
        docker_cfg.extra_env["VLLM_API_KEY"] = api_key

    # Pull image first
    console.print("  [cyan]Pulling vLLM Docker image...[/cyan]")
    with console.status("[cyan]Pulling image...[/cyan]"):
        ok, msg = pull_vllm_image(docker_cfg.image)
    if not ok:
        print_error(msg)
        return
    print_success(msg)

    # Start container
    console.print(f"  [cyan]Starting container '{name}'...[/cyan]")
    ok, msg = run_vllm_container(docker_cfg)
    if ok:
        print_success(msg)
        console.print(f"  [dim]API available at: http://localhost:{port}/v1[/dim]")
        console.print(f"  [dim]View logs: docker logs -f {name}[/dim]")
    else:
        print_error(msg)


@docker.command("stop")
@click.option("--name", default="multigpu-vllm", help="Container name")
def docker_stop(name: str) -> None:
    """Stop the vLLM Docker container."""
    from .docker_manager import stop_vllm_container
    from .ui import print_banner, print_success, print_error

    print_banner(small=True)
    ok, msg = stop_vllm_container(name)
    if ok:
        print_success(msg)
    else:
        print_error(msg)


@docker.command("status")
def docker_status() -> None:
    """Show Docker container status."""
    from .docker_manager import get_container_status
    from .ui import print_banner, print_docker_status

    print_banner(small=True)
    status = get_container_status()
    print_docker_status(status, "multigpu-vllm")


@docker.command("logs")
@click.option("--name", default="multigpu-vllm", help="Container name")
@click.option("--lines", "-n", default=50, help="Number of lines")
def docker_logs(name: str, lines: int) -> None:
    """Show Docker container logs."""
    from .docker_manager import get_container_logs
    from .ui import print_banner

    print_banner(small=True)
    logs = get_container_logs(name, lines)
    if logs:
        console.print(Panel(logs, title=f"[bold]Logs: {name}[/bold]", border_style="dim"))
    else:
        console.print("  [dim]No logs available[/dim]")


@docker.command("compose")
@click.argument("model")
@click.option("--port", default=8000, help="Host port")
@click.option("--output", "-o", default="docker-compose.yml", help="Output file")
@click.option("--api-key", default="", help="vLLM API key")
@click.option("--hf-token", default="", help="HuggingFace token")
def docker_compose(model: str, port: int, output: str, api_key: str, hf_token: str) -> None:
    """Generate a docker-compose.yml for vLLM."""
    from .gpu_detect import detect_gpus
    from .vllm_config import calculate_optimal_config
    from .docker_manager import DockerConfig, generate_docker_compose
    from .ui import print_banner, print_success

    print_banner(small=True)

    with console.status("[cyan]Generating docker-compose.yml...[/cyan]"):
        gpus = detect_gpus()
        vllm_cfg = calculate_optimal_config(gpus)

        docker_cfg = DockerConfig(
            host_port=port,
            model=model,
            huggingface_token=hf_token,
            vllm_args=vllm_cfg.to_cli_args(),
            extra_env=vllm_cfg.to_env_dict(),
        )

        compose = generate_docker_compose(docker_cfg, api_key)

    with open(output, "w") as f:
        f.write(compose)

    print_success(f"docker-compose.yml written to: {output}")
    console.print(f"  [dim]Run with: [bold]docker compose up -d[/bold][/dim]")


@docker.command("setup")
def docker_setup() -> None:
    """Install Docker and NVIDIA Container Toolkit."""
    from .docker_manager import (
        is_docker_installed,
        is_nvidia_docker_installed,
        install_nvidia_container_toolkit,
    )
    from .ui import print_banner, print_success, print_error, print_info, confirm

    print_banner(small=True)

    if not is_docker_installed():
        print_info("Installing Docker...")
        if confirm("Install Docker?"):
            import subprocess
            try:
                subprocess.run(
                    ["sudo", "apt-get", "install", "-y", "docker.io"],
                    check=True, timeout=300,
                )
                subprocess.run(
                    ["sudo", "usermod", "-aG", "docker", "$USER"],
                    check=True, timeout=10,
                )
                print_success("Docker installed")
            except subprocess.SubprocessError as e:
                print_error(f"Failed: {e}")
                return
    else:
        print_success("Docker is already installed")

    if not is_nvidia_docker_installed():
        print_info("Installing NVIDIA Container Toolkit...")
        if confirm("Install NVIDIA Container Toolkit?"):
            with console.status("[cyan]Installing...[/cyan]"):
                ok, msg = install_nvidia_container_toolkit()
            if ok:
                print_success(msg)
            else:
                print_error(msg)
    else:
        print_success("NVIDIA Container Toolkit is already installed")


# ──────────────────────────────────────────────
# OPTIMIZE Command
# ──────────────────────────────────────────────
@main.command()
def optimize() -> None:
    """Apply system-level optimizations for multi-GPU vLLM inference."""
    from .gpu_detect import detect_gpus
    from .vllm_config import apply_system_optimizations
    from .ui import (
        print_banner,
        print_gpu_table,
        print_optimization_results,
        confirm,
    )

    print_banner(small=True)

    with console.status("[cyan]Detecting GPUs...[/cyan]"):
        gpus = detect_gpus()

    print_gpu_table(gpus)
    console.print()

    if not confirm("Apply system optimizations? (requires sudo)"):
        return

    with console.status("[cyan]Applying optimizations...[/cyan]"):
        results = apply_system_optimizations(gpus)

    print_optimization_results(results)


# ──────────────────────────────────────────────
# STATUS Command
# ──────────────────────────────────────────────
@main.command()
def status() -> None:
    """Show complete system status: GPUs, drivers, vLLM, Docker, API."""
    from .gpu_detect import detect_gpus
    from .vllm_config import calculate_optimal_config
    from .api_manager import is_vllm_running, get_ngrok_status, APIConfig
    from .docker_manager import get_container_status
    from .ui import (
        print_banner,
        print_gpu_table,
        print_vllm_config,
        print_api_status,
        print_docker_status,
    )

    print_banner()

    # GPU Detection
    with console.status("[cyan]Scanning system...[/cyan]"):
        gpus = detect_gpus()

    print_gpu_table(gpus)
    console.print()

    # vLLM Config
    if gpus:
        config = calculate_optimal_config(gpus)
        print_vllm_config(config)
        console.print()

    # API Status
    vllm_st = is_vllm_running()
    ngrok_st = get_ngrok_status()
    print_api_status(vllm_st, ngrok_st)

    api_cfg = APIConfig.load()
    if api_cfg.api_key:
        console.print(f"  [cyan]API Auth:[/cyan] {api_cfg.auth_method} (key configured)")
    console.print()

    # Docker Status
    docker_st = get_container_status()
    print_docker_status(docker_st, "multigpu-vllm")
    console.print()


if __name__ == "__main__":
    main()

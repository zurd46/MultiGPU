"""MultiGPU CLI - GPU Driver Manager & Inference Optimizer.

Supports: NVIDIA/AMD/Intel (Linux) and Apple Silicon (macOS) with MLX.

Usage:
    multigpu detect          Detect and display all GPUs
    multigpu drivers         List & install GPU drivers / MLX framework
    multigpu vllm            Configure & optimize vLLM (Linux) or MLX-LM (macOS)
    multigpu mlx             Run MLX-LM server on Apple Silicon
    multigpu api             Manage API endpoints
    multigpu docker          Run vLLM in Docker with GPUs (Linux)
    multigpu optimize        Apply system optimizations
    multigpu status          Show full system status
"""

from __future__ import annotations

import platform
import sys

import click
from rich.console import Console
from rich.panel import Panel
from rich import box

from . import __version__
from .gpu_detect import IS_MACOS

console = Console()


def _run_startup_dashboard() -> None:
    """Auto-scan system and display full dashboard on every startup."""
    from .gpu_detect import detect_gpus
    from .drivers import list_drivers_for_gpu, analyze_mixed_gpus
    from .vllm_config import calculate_optimal_config
    from .ui import print_banner, print_startup_dashboard

    print_banner()

    with console.status("[bold cyan]Scanning GPUs, drivers & system...[/bold cyan]"):
        gpus = detect_gpus()
        driver_map = {}
        for gpu in gpus:
            driver_map[gpu.index] = list_drivers_for_gpu(gpu)
        vllm_cfg = calculate_optimal_config(gpus)

    # Build readiness checks
    readiness = {"issues": []}
    drivers_ok = all(
        (g.driver_in_use or g.driver_version) for g in gpus
    ) if gpus else False
    readiness["driver_ok"] = drivers_ok
    readiness["multi_gpu"] = len(gpus) > 1

    compute_gpus = [g for g in gpus if g.vendor in ("NVIDIA", "AMD", "Apple")]
    readiness["vllm_ready"] = drivers_ok and len(compute_gpus) > 0

    if not drivers_ok and gpus:
        missing = [g for g in gpus if not g.driver_in_use and not g.driver_version]
        for g in missing:
            readiness["issues"].append(
                f"GPU {g.index} ({g.model}) has no active driver"
            )

    if not compute_gpus and gpus:
        readiness["issues"].append("No NVIDIA, AMD, or Apple compute GPUs found for inference")

    # Apple Silicon: check MLX availability
    apple_gpus = [g for g in gpus if g.vendor == "Apple"]
    if apple_gpus:
        try:
            import importlib
            if importlib.util.find_spec("mlx") is None:
                readiness["issues"].append(
                    "MLX not installed — run: pip install mlx mlx-lm"
                )
                readiness["vllm_ready"] = False
            elif importlib.util.find_spec("mlx_lm") is None:
                readiness["issues"].append(
                    "MLX-LM not installed — run: pip install mlx-lm"
                )
        except (ImportError, ModuleNotFoundError):
            readiness["issues"].append("MLX not installed — run: pip install mlx mlx-lm")

    # Mixed NVIDIA GPU analysis
    nvidia_gpus = [g for g in gpus if g.vendor == "NVIDIA"]
    if len(nvidia_gpus) > 1:
        analysis = analyze_mixed_gpus(nvidia_gpus)
        readiness["mixed_gpu_analysis"] = analysis
        if analysis.is_mixed:
            readiness["issues"].append(
                f"Mixed NVIDIA architectures: {analysis.oldest_arch} + {analysis.newest_arch} "
                f"(need driver {analysis.min_driver_needed}+)"
            )
        if not analysis.compatible:
            readiness["vllm_ready"] = False
            for w in analysis.warnings:
                readiness["issues"].append(w)

    for w in vllm_cfg.warnings:
        readiness["issues"].append(w)

    print_startup_dashboard(gpus, driver_map, vllm_cfg, readiness)


# ──────────────────────────────────────────────
# Main CLI Group
# ──────────────────────────────────────────────
@click.group(invoke_without_command=True)
@click.version_option(__version__, prog_name="multigpu")
@click.pass_context
def main(ctx: click.Context) -> None:
    """MultiGPU - GPU Driver Manager & vLLM Multi-GPU Optimizer."""
    if ctx.invoked_subcommand is None:
        _run_startup_dashboard()


# ──────────────────────────────────────────────
# AUTO Command - does everything automatically
# ──────────────────────────────────────────────
@main.command()
@click.option("--yes", "-y", is_flag=True, help="Skip all confirmation prompts")
def auto(yes: bool) -> None:
    """Automatically detect GPUs, install drivers, and optimize for vLLM.

    This is the one-command setup: it scans your system, installs the correct
    drivers for each GPU, applies system optimizations, and configures
    everything for optimal multi-GPU vLLM inference.
    """
    from .gpu_detect import detect_gpus
    from .drivers import (
        list_drivers_for_gpu,
        install_driver,
        install_nvidia_driver_auto,
        install_nvidia_for_mixed_gpus,
        analyze_mixed_gpus,
        setup_nvidia_persistence,
        setup_amd_rocm,
    )
    from .vllm_config import calculate_optimal_config, apply_system_optimizations
    from .ui import (
        print_banner,
        print_success,
        print_error,
        print_warning,
        print_info,
        confirm,
        print_optimization_results,
        print_vllm_config,
        print_gpu_table,
    )

    print_banner()
    console.print("[bold]Running full automatic setup...[/bold]\n")

    # ── Step 1: Detect GPUs ──
    console.print("[bold cyan]━━━ Step 1/5: GPU Detection ━━━[/bold cyan]\n")
    with console.status("[cyan]Scanning for GPUs...[/cyan]"):
        gpus = detect_gpus()

    if not gpus:
        print_error("No GPUs detected. Cannot proceed.")
        print_info("Make sure GPUs are physically installed and visible to the OS.")
        print_info("Install pciutils: sudo apt install pciutils")
        return

    print_gpu_table(gpus)
    console.print()

    # ── Step 2: Install/Update Drivers ──
    console.print("[bold cyan]━━━ Step 2/5: Driver Installation ━━━[/bold cyan]\n")

    nvidia_gpus = [g for g in gpus if g.vendor == "NVIDIA"]
    amd_gpus = [g for g in gpus if g.vendor == "AMD"]
    apple_gpus = [g for g in gpus if g.vendor == "Apple"]

    drivers_changed = False

    # ── Apple Silicon: install MLX stack ──
    if apple_gpus:
        gpu = apple_gpus[0]
        print_info(f"Apple Silicon detected: {gpu.chip_name or 'Apple GPU'}")
        print_info(f"Unified Memory: {gpu.vram_mb // 1024 if gpu.vram_mb else '?'} GB")
        print_success("Metal driver: built-in (always active)")

        from .drivers import install_mlx_stack, _get_python_package_version
        mlx_ver = _get_python_package_version("mlx")
        mlx_lm_ver = _get_python_package_version("mlx-lm")

        if mlx_ver and mlx_lm_ver:
            print_success(f"MLX {mlx_ver} and MLX-LM {mlx_lm_ver} already installed")
            if yes or confirm("Upgrade MLX stack to latest?"):
                with console.status("[cyan]Upgrading MLX stack...[/cyan]"):
                    ok, msg = install_mlx_stack(auto_yes=True)
                if ok:
                    print_success(msg)
                else:
                    print_warning(msg)
        else:
            print_warning("MLX framework not fully installed")
            if yes or confirm("Install MLX + MLX-LM for Apple Silicon inference?"):
                with console.status("[cyan]Installing MLX stack...[/cyan]"):
                    ok, msg = install_mlx_stack(auto_yes=True)
                if ok:
                    print_success(msg)
                    drivers_changed = True
                else:
                    print_error(msg)

    if nvidia_gpus:
        # Analyze mixed-GPU compatibility first
        analysis = analyze_mixed_gpus(nvidia_gpus)

        # Show architecture info per GPU
        for gpu in nvidia_gpus:
            arch = analysis.architectures.get(gpu.index, "unknown")
            print_info(f"GPU {gpu.index}: {gpu.model} — [bold]{arch}[/bold] architecture")

        if analysis.is_mixed:
            print_warning(f"Mixed GPU architectures: {analysis.oldest_arch} + {analysis.newest_arch}")
            print_info(f"Minimum driver branch needed for all GPUs: {analysis.min_driver_needed}+")

        if not analysis.compatible:
            print_error("Incompatible GPU combination detected!")
            for w in analysis.warnings:
                print_error(w)
            print_info("Consider removing the incompatible GPU or using separate driver setups.")
        else:
            # Show any warnings
            for w in analysis.warnings:
                print_warning(w)
            for i in analysis.info:
                print_info(i)

            all_have_drivers = all(g.driver_in_use for g in nvidia_gpus)

            if all_have_drivers:
                print_success(f"NVIDIA driver active: {nvidia_gpus[0].driver_version or nvidia_gpus[0].driver_in_use}")

                # Check if current driver is sufficient for all GPUs
                from .drivers import _get_current_nvidia_driver, _get_driver_branch
                current = _get_current_nvidia_driver()
                current_branch = _get_driver_branch(current)

                if current_branch < analysis.min_driver_needed:
                    print_warning(
                        f"Current driver {current} (branch {current_branch}) is TOO OLD "
                        f"for {analysis.newest_arch} GPU(s). Need branch {analysis.min_driver_needed}+"
                    )
                    if yes or confirm(f"Upgrade driver to support all GPUs?"):
                        console.print("  [cyan]Finding best driver for all GPUs...[/cyan]")
                        with console.status("[cyan]Installing compatible driver...[/cyan]"):
                            ok, msg = install_nvidia_for_mixed_gpus(nvidia_gpus, auto_yes=True)
                        if ok:
                            print_success(msg)
                            drivers_changed = True
                        else:
                            print_error(msg)
                else:
                    print_success(f"Driver branch {current_branch} supports all GPU architectures")

                    # Still check for newer recommended
                    drivers = list_drivers_for_gpu(nvidia_gpus[0])
                    recommended = [d for d in drivers if d.is_recommended and not d.is_installed]
                    if recommended:
                        rec_branch = _get_driver_branch(recommended[0].version)
                        if rec_branch >= analysis.min_driver_needed:
                            print_info(f"Newer recommended driver available: {recommended[0].package}")
                            if yes or confirm(f"Upgrade to {recommended[0].package}?"):
                                with console.status(f"[cyan]Installing {recommended[0].package}...[/cyan]"):
                                    ok, msg = install_driver(recommended[0], auto_yes=True)
                                if ok:
                                    print_success(msg)
                                    drivers_changed = True
                                else:
                                    print_error(msg)
                    else:
                        print_success("Already on the latest recommended driver")
            else:
                # No driver loaded — install using mixed-GPU aware logic
                print_warning("NVIDIA GPU(s) detected without active driver")
                if yes or confirm("Install the correct NVIDIA driver for all GPUs?"):
                    if analysis.is_mixed:
                        console.print("  [cyan]Finding best driver for mixed GPU setup...[/cyan]")
                        with console.status("[cyan]Installing driver compatible with all GPUs...[/cyan]"):
                            ok, msg = install_nvidia_for_mixed_gpus(nvidia_gpus, auto_yes=True)
                    else:
                        console.print("  [cyan]Auto-installing recommended NVIDIA driver...[/cyan]")
                        with console.status("[cyan]Installing NVIDIA driver (this may take a few minutes)...[/cyan]"):
                            ok, msg = install_nvidia_driver_auto()

                    if ok:
                        print_success(msg)
                        drivers_changed = True
                    else:
                        print_error(msg)
                        # Fallback: try specific driver
                        print_info("Trying fallback: searching specific driver packages...")
                        from .drivers import find_best_driver_for_all_gpus
                        best = find_best_driver_for_all_gpus(nvidia_gpus)
                        if best:
                            console.print(f"  [cyan]Installing {best.package}...[/cyan]")
                            ok, msg = install_driver(best, auto_yes=True)
                            if ok:
                                print_success(msg)
                                drivers_changed = True
                            else:
                                print_error(msg)

    if amd_gpus:
        all_have_drivers = all(g.driver_in_use for g in amd_gpus)

        if all_have_drivers:
            print_success(f"AMD driver already active: {amd_gpus[0].driver_version or amd_gpus[0].driver_in_use}")
        else:
            print_warning("AMD GPU(s) detected — installing ROCm stack")
            if yes or confirm("Install ROCm for AMD GPU compute?"):
                with console.status("[cyan]Installing ROCm (this may take several minutes)...[/cyan]"):
                    ok, msg = setup_amd_rocm()
                if ok:
                    print_success(msg)
                    drivers_changed = True
                else:
                    print_error(msg)

    if drivers_changed:
        console.print()
        print_warning("A reboot may be required to activate new drivers.")
        print_info("After reboot, run [bold]multigpu[/bold] again to verify.\n")

    console.print()

    # ── Step 3: System Optimizations ──
    console.print("[bold cyan]━━━ Step 3/5: System Optimizations ━━━[/bold cyan]\n")

    if yes or confirm("Apply system optimizations? (requires sudo)"):
        with console.status("[cyan]Applying optimizations...[/cyan]"):
            results = apply_system_optimizations(gpus)
        print_optimization_results(results)
    else:
        print_info("Skipped system optimizations")

    console.print()

    # ── Step 4: Docker + vLLM Setup (Linux) / MLX Verify (macOS) ──
    console.print("[bold cyan]━━━ Step 4/5: Inference Backend Setup ━━━[/bold cyan]\n")

    if apple_gpus:
        # macOS: Docker GPU passthrough not available — use native MLX
        print_info("Apple Silicon: using native MLX-LM (no Docker needed for GPU inference)")
        print_info("MLX-LM provides an OpenAI-compatible API at /v1/chat/completions")

        # Verify MLX is importable
        try:
            import importlib
            if importlib.util.find_spec("mlx_lm"):
                print_success("MLX-LM is ready for serving models")
            else:
                print_warning("MLX-LM not found — run: pip install mlx-lm")
        except (ImportError, ModuleNotFoundError):
            print_warning("MLX-LM not found — run: pip install mlx-lm")
    else:
        from .docker_manager import (
            is_docker_installed,
            is_nvidia_docker_installed,
            install_nvidia_container_toolkit,
            pull_vllm_image,
        )

        if not is_docker_installed():
            print_warning("Docker is not installed")
            if yes or confirm("Install Docker?"):
                import subprocess as sp
                try:
                    sp.run(["sudo", "apt-get", "install", "-y", "docker.io"], check=True, timeout=300,
                           capture_output=True, text=True)
                    sp.run(["sudo", "systemctl", "enable", "--now", "docker"], check=False, timeout=30,
                           capture_output=True, text=True)
                    print_success("Docker installed and started")
                except sp.SubprocessError as e:
                    print_error(f"Docker installation failed: {e}")
            else:
                print_info("Skipped Docker installation")
        else:
            print_success("Docker is installed")

        # NVIDIA Container Toolkit
        nvidia_gpus_present = any(g.vendor == "NVIDIA" for g in gpus)
        if nvidia_gpus_present and is_docker_installed():
            if not is_nvidia_docker_installed():
                print_warning("NVIDIA Container Toolkit not detected")
                if yes or confirm("Install NVIDIA Container Toolkit for Docker GPU support?"):
                    with console.status("[cyan]Installing NVIDIA Container Toolkit...[/cyan]"):
                        ok, msg = install_nvidia_container_toolkit()
                    if ok:
                        print_success(msg)
                    else:
                        print_error(msg)
            else:
                print_success("NVIDIA Container Toolkit is ready")

        # Pull vLLM Docker image
        if is_docker_installed():
            console.print()
            print_info("Pulling latest vLLM Docker image...")
            with console.status("[cyan]Pulling vllm/vllm-openai:latest...[/cyan]"):
                ok, msg = pull_vllm_image()
            if ok:
                print_success(msg)
            else:
                print_warning(f"Could not pull image: {msg}")
                print_info("You can pull manually later: docker pull vllm/vllm-openai:latest")

    console.print()

    # ── Step 5: vLLM Configuration + docker-compose ──
    console.print("[bold cyan]━━━ Step 5/5: vLLM Configuration ━━━[/bold cyan]\n")

    # Re-scan GPUs if drivers changed (values may have updated)
    if drivers_changed:
        with console.status("[cyan]Re-scanning GPUs with new drivers...[/cyan]"):
            gpus = detect_gpus()

    config = calculate_optimal_config(gpus)
    print_vllm_config(config)

    # Generate launch files
    console.print()
    import os as _os

    if config.backend == "mlx":
        # macOS: generate MLX-LM launch script
        script_path = "launch_mlx.sh"
        script_content = config.to_script("<YOUR_MODEL>", 8000)
        try:
            with open(script_path, "w") as f:
                f.write(script_content)
            _os.chmod(script_path, 0o755)
            print_success(f"MLX-LM launch script saved: ./{script_path}")
        except OSError:
            pass

        console.print()
        console.print(Panel(
            "[bold green]Setup complete![/bold green]\n\n"
            "  Your Apple Silicon Mac is configured for MLX inference.\n\n"
            "  [bold]Start MLX-LM server:[/bold]\n"
            "  [cyan]multigpu mlx run <model>[/cyan]   (e.g. mlx-community/Llama-3.1-8B-Instruct-4bit)\n\n"
            "  [bold]Or use the script:[/bold]\n"
            "  1. Edit [cyan]launch_mlx.sh[/cyan] → set your model name\n"
            "  2. Run [cyan]./launch_mlx.sh[/cyan]\n"
            "  3. API at: [cyan]http://localhost:8000/v1[/cyan]\n\n"
            "  [dim]Use mlx-community models on HuggingFace for best MLX performance[/dim]",
            title="[bold cyan]◆ All Done[/bold cyan]",
            border_style="green",
            padding=(1, 2),
        ))
    else:
        from .docker_manager import DockerConfig, generate_docker_compose

        docker_cfg = DockerConfig(
            model="<YOUR_MODEL>",
            vllm_args=config.to_cli_args(),
            extra_env=config.to_env_dict(),
        )
        compose_content = generate_docker_compose(docker_cfg)

        try:
            with open("docker-compose.yml", "w") as f:
                f.write(compose_content)
            print_success("docker-compose.yml generated")
        except OSError:
            pass

        # Also generate shell script as fallback
        script_path = "launch_vllm.sh"
        script_content = config.to_script("<YOUR_MODEL>", 8000)
        try:
            with open(script_path, "w") as f:
                f.write(script_content)
            _os.chmod(script_path, 0o755)
            print_success(f"Fallback launch script saved: ./{script_path}")
        except OSError:
            pass

        console.print()
        console.print(Panel(
            "[bold green]Setup complete![/bold green]\n\n"
            "  Your system is fully configured for multi-GPU vLLM inference via Docker.\n\n"
            "  [bold]Start vLLM (Docker — recommended):[/bold]\n"
            "  1. Edit [cyan]docker-compose.yml[/cyan] → set your model name\n"
            "  2. Run [cyan]docker compose up -d[/cyan]\n"
            "  3. API at: [cyan]http://localhost:8000/v1[/cyan]\n\n"
            "  [bold]Or one-liner:[/bold]\n"
            "  [cyan]multigpu docker run <model>[/cyan]   (auto-configures everything)\n\n"
            "  [dim]Fallback (no Docker): ./launch_vllm.sh[/dim]",
        title="[bold cyan]◆ All Done[/bold cyan]",
        border_style="green",
        padding=(1, 2),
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
        models = get_model_size_recommendation(total_vram, backend=config.backend)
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


# ──────────────────────────────────────────────
# MLX Command Group (Apple Silicon)
# ──────────────────────────────────────────────
@main.group(invoke_without_command=True)
@click.pass_context
def mlx(ctx: click.Context) -> None:
    """Run MLX-LM inference on Apple Silicon (macOS only)."""
    if ctx.invoked_subcommand is None:
        ctx.invoke(mlx_status)


@mlx.command("run")
@click.argument("model")
@click.option("--port", default=8000, help="API port")
def mlx_run(model: str, port: int) -> None:
    """Start MLX-LM server with a model (OpenAI-compatible API)."""
    from .docker_manager import start_mlx_server
    from .ui import print_banner, print_success, print_error

    print_banner(small=True)

    if not IS_MACOS:
        print_error("MLX is only available on macOS with Apple Silicon")
        return

    console.print(f"  [cyan]Starting MLX-LM server with model: {model}[/cyan]")
    with console.status("[cyan]Loading model...[/cyan]"):
        ok, msg = start_mlx_server(model, port)
    if ok:
        print_success(msg)
    else:
        print_error(msg)


@mlx.command("stop")
def mlx_stop() -> None:
    """Stop the running MLX-LM server."""
    from .docker_manager import stop_mlx_server
    from .ui import print_banner, print_success

    print_banner(small=True)
    ok, msg = stop_mlx_server()
    print_success(msg)


@mlx.command("status")
def mlx_status() -> None:
    """Show MLX-LM server status."""
    from .docker_manager import get_mlx_server_status
    from .ui import print_banner

    print_banner(small=True)

    status = get_mlx_server_status()
    if status and status.get("running"):
        console.print(Panel(
            f"[green]● Running[/green]\n"
            f"  Backend: [bold magenta]MLX-LM[/bold magenta]\n"
            f"  PIDs: {', '.join(status.get('pids', []))}\n"
            f"  API: [cyan]http://localhost:8000/v1[/cyan]",
            title="[bold]MLX-LM Server Status[/bold]",
            border_style="green",
        ))
    else:
        console.print(Panel(
            "[dim]● Not running[/dim]\n\n"
            "  Start with: [cyan]multigpu mlx run <model>[/cyan]\n"
            "  Example:    [cyan]multigpu mlx run mlx-community/Llama-3.1-8B-Instruct-4bit[/cyan]",
            title="[bold]MLX-LM Server Status[/bold]",
            border_style="dim",
        ))


@mlx.command("launch")
@click.argument("model")
@click.option("--port", default=8000, help="API port")
def mlx_launch(model: str, port: int) -> None:
    """Generate an MLX-LM launch command for your Mac."""
    from .gpu_detect import detect_gpus
    from .vllm_config import calculate_optimal_config
    from .ui import print_banner

    print_banner(small=True)

    with console.status("[cyan]Calculating optimal config...[/cyan]"):
        gpus = detect_gpus()
        config = calculate_optimal_config(gpus)

    cmd = config.to_launch_command(model, port)
    console.print(Panel(
        f"[green]{cmd}[/green]",
        title="[bold]MLX-LM Launch Command[/bold]",
        border_style="green",
        padding=(1, 2),
    ))


@mlx.command("script")
@click.argument("model")
@click.option("--port", default=8000, help="API port")
@click.option("--output", "-o", default="launch_mlx.sh", help="Output script path")
def mlx_script(model: str, port: int, output: str) -> None:
    """Generate an MLX-LM launch script."""
    from .gpu_detect import detect_gpus
    from .vllm_config import calculate_optimal_config
    from .ui import print_banner, print_success
    import os

    print_banner(small=True)

    with console.status("[cyan]Generating MLX launch script...[/cyan]"):
        gpus = detect_gpus()
        config = calculate_optimal_config(gpus)
        script = config.to_script(model, port)

    with open(output, "w") as f:
        f.write(script)
    os.chmod(output, 0o755)

    print_success(f"MLX-LM launch script written to: {output}")
    console.print(f"  [dim]Run with: [bold]./{output}[/bold][/dim]")


# ──────────────────────────────────────────────
# Update drivers install for Apple
# ──────────────────────────────────────────────
# Patch: make `drivers install --auto` work on macOS
_original_drivers_install_callback = drivers_install.callback


@drivers_install.callback
def _patched_drivers_install(package, auto, gpu):
    if IS_MACOS and auto:
        from .drivers import install_mlx_stack
        from .ui import print_banner, print_success, print_error

        print_banner(small=True)
        console.print("  [cyan]Auto-installing MLX stack for Apple Silicon...[/cyan]")
        with console.status("[cyan]Installing MLX + MLX-LM...[/cyan]"):
            ok, msg = install_mlx_stack(auto_yes=True)
        if ok:
            print_success(msg)
        else:
            print_error(msg)
        return

    return _original_drivers_install_callback(package, auto, gpu)


if __name__ == "__main__":
    main()

"""Rich UI components for the MultiGPU CLI."""

from __future__ import annotations

from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text
from rich.columns import Columns
from rich.padding import Padding
from rich import box

console = Console()

BANNER = r"""[bold cyan]
 ███╗   ███╗██╗   ██╗██╗  ████████╗██╗ ██████╗ ██████╗ ██╗   ██╗
 ████╗ ████║██║   ██║██║  ╚══██╔══╝██║██╔════╝ ██╔══██╗██║   ██║
 ██╔████╔██║██║   ██║██║     ██║   ██║██║  ███╗██████╔╝██║   ██║
 ██║╚██╔╝██║██║   ██║██║     ██║   ██║██║   ██║██╔═══╝ ██║   ██║
 ██║ ╚═╝ ██║╚██████╔╝███████╗██║   ██║╚██████╔╝██║     ╚██████╔╝
 ╚═╝     ╚═╝ ╚═════╝ ╚══════╝╚═╝   ╚═╝ ╚═════╝ ╚═╝      ╚═════╝[/bold cyan]
[dim]  GPU Driver Manager & vLLM Multi-GPU Optimizer[/dim]
"""

BANNER_SMALL = "[bold cyan]◆ MultiGPU[/bold cyan] [dim]— GPU Driver Manager & Inference Optimizer[/dim]"


def print_banner(small: bool = False) -> None:
    """Print the application banner."""
    if small:
        console.print(BANNER_SMALL)
        console.print()
    else:
        console.print(BANNER)


def print_gpu_table(gpus: list) -> None:
    """Print a rich table of detected GPUs."""
    from .platform_utils import IS_MACOS

    if not gpus:
        if IS_MACOS:
            hint = "Run [cyan]system_profiler SPDisplaysDataType[/cyan] to check GPU visibility"
        else:
            hint = "Make sure lspci is installed: [cyan]sudo apt install pciutils[/cyan]"
        console.print(Panel(
            f"[yellow]No GPUs detected.[/yellow]\n{hint}",
            title="[bold]GPU Detection[/bold]",
            border_style="yellow",
        ))
        return

    # Check if we have Apple Silicon GPUs
    has_apple = any(getattr(g, 'vendor', '') == "Apple" for g in gpus)

    table = Table(
        title="[bold]Detected GPUs[/bold]",
        box=box.ROUNDED,
        show_lines=True,
        title_style="bold cyan",
        border_style="bright_blue",
        header_style="bold white on dark_blue",
        row_styles=["", "dim"],
    )

    table.add_column("#", style="bold", width=3, justify="center")
    table.add_column("Vendor", width=8)
    table.add_column("Model", min_width=25)

    if has_apple:
        table.add_column("Memory", width=12, justify="right")
        table.add_column("GPU Cores", width=10, justify="right")
        table.add_column("Driver", width=14)
        table.add_column("Chip", width=12)
        table.add_column("Metal", width=14)
    else:
        table.add_column("VRAM", width=10, justify="right")
        table.add_column("Driver", width=14)
        table.add_column("PCIe", width=12)
        table.add_column("Temp", width=6, justify="right")
        table.add_column("PCI Slot", width=14)

    for gpu in gpus:
        vendor_text = Text(gpu.vendor, style=f"bold {gpu.vendor_color}")

        if has_apple and gpu.vendor == "Apple":
            vram = f"{gpu.vram_mb:,} MB" if gpu.vram_mb else "N/A"
            cores = str(gpu.gpu_core_count) if gpu.gpu_core_count else "N/A"
            driver = gpu.driver_version or "Metal"
            chip = gpu.chip_name or "Apple Silicon"
            metal = gpu.metal_family or "Metal"
            table.add_row(str(gpu.index), vendor_text, gpu.model, vram, cores, driver, chip, metal)
        else:
            vram = f"{gpu.vram_mb:,} MB" if gpu.vram_mb else "N/A"
            driver = gpu.driver_version or gpu.driver_in_use or "N/A"
            pcie = f"{gpu.pcie_link_speed} {gpu.pcie_link_width}" if gpu.pcie_link_speed else "N/A"
            temp = f"{gpu.temperature_c}°C" if gpu.temperature_c is not None else "N/A"
            table.add_row(str(gpu.index), vendor_text, gpu.model, vram, driver, pcie, temp, gpu.pci_slot)

    console.print(table)

    # Print topology info if multi-GPU
    multi = [g for g in gpus if g.peer_gpus]
    if multi:
        console.print()
        topo_table = Table(
            title="[bold]GPU Topology[/bold]",
            box=box.SIMPLE_HEAVY,
            border_style="cyan",
            header_style="bold",
        )
        topo_table.add_column("GPU", width=6)
        topo_table.add_column("Peers", min_width=20)
        topo_table.add_column("NUMA Node", width=10)

        for gpu in gpus:
            peers = ", ".join(f"GPU {p}" for p in gpu.peer_gpus) if gpu.peer_gpus else "None"
            numa = str(gpu.numa_node) if gpu.numa_node is not None else "N/A"
            topo_table.add_row(f"GPU {gpu.index}", peers, numa)

        console.print(topo_table)


def print_driver_table(drivers: list) -> None:
    """Print available drivers."""
    if not drivers:
        console.print("[yellow]No drivers found in package repositories.[/yellow]")
        return

    table = Table(
        title="[bold]Available Drivers[/bold]",
        box=box.ROUNDED,
        border_style="green",
        header_style="bold white on dark_green",
    )

    table.add_column("#", width=3, justify="center")
    table.add_column("Package", min_width=25)
    table.add_column("Version", width=14)
    table.add_column("Status", width=14)
    table.add_column("", width=14)

    for i, d in enumerate(drivers):
        status = "[green]✓ Installed[/green]" if d.is_installed else "[dim]Not installed[/dim]"
        rec = "[bold yellow]★ Recommended[/bold yellow]" if d.is_recommended else ""
        table.add_row(str(i), d.package, d.version, status, rec)

    console.print(table)


def print_vllm_config(config) -> None:
    """Print vLLM configuration."""
    table = Table(
        title="[bold]vLLM Optimal Configuration[/bold]",
        box=box.DOUBLE_EDGE,
        border_style="magenta",
        header_style="bold white on purple4",
        show_lines=True,
    )

    table.add_column("Parameter", style="bold cyan", min_width=28)
    table.add_column("Value", min_width=30)

    table.add_row("Tensor Parallel Size", f"[bold]{config.tensor_parallel_size}[/bold]")
    table.add_row("Pipeline Parallel Size", str(config.pipeline_parallel_size))
    table.add_row("GPU Memory Utilization", f"{config.gpu_memory_utilization:.0%}")
    table.add_row("Max Model Length", str(config.max_model_len or "auto"))
    table.add_row("Data Type", config.dtype)
    table.add_row("Max Sequences", str(config.max_num_seqs))
    table.add_row("Swap Space", f"{config.swap_space_gb} GB")
    table.add_row("Block Size", str(config.block_size))
    table.add_row("Prefix Caching", "✓ Enabled" if config.enable_prefix_caching else "✗ Disabled")

    if config.cuda_visible_devices:
        table.add_row("CUDA Visible Devices", config.cuda_visible_devices)

    console.print(table)

    # Environment variables
    env = config.to_env_dict()
    if env:
        env_table = Table(
            title="[bold]Environment Variables[/bold]",
            box=box.SIMPLE,
            border_style="blue",
        )
        env_table.add_column("Variable", style="cyan")
        env_table.add_column("Value", style="white")
        for k, v in env.items():
            env_table.add_row(k, v)
        console.print(env_table)

    # Warnings
    if config.warnings:
        console.print()
        for w in config.warnings:
            console.print(f"  [bold yellow]⚠[/bold yellow]  {w}")

    # Recommendations
    if config.recommendations:
        console.print()
        rec_panel = Panel(
            "\n".join(f"[green]→[/green] {r}" for r in config.recommendations),
            title="[bold green]Recommendations[/bold green]",
            border_style="green",
            padding=(1, 2),
        )
        console.print(rec_panel)


def print_model_suggestions(models: list[dict]) -> None:
    """Print model size recommendations."""
    if not models:
        return

    table = Table(
        title="[bold]Suggested Models for Your Hardware[/bold]",
        box=box.ROUNDED,
        border_style="cyan",
        header_style="bold",
    )
    table.add_column("Model", min_width=30)
    table.add_column("Size", width=12, justify="right")
    table.add_column("Quantization", width=12)

    for m in models:
        table.add_row(m["name"], m["size"], m["quant"])

    console.print(table)


def print_optimization_results(results: list[tuple[str, bool, str]]) -> None:
    """Print system optimization results."""
    table = Table(
        title="[bold]System Optimizations[/bold]",
        box=box.ROUNDED,
        border_style="yellow",
        header_style="bold",
    )
    table.add_column("Optimization", min_width=30)
    table.add_column("Status", width=10, justify="center")
    table.add_column("Details", min_width=30)

    for name, success, msg in results:
        status = "[green]✓[/green]" if success else "[red]✗[/red]"
        table.add_row(name, status, msg)

    console.print(table)


def print_docker_status(status: dict | None, name: str) -> None:
    """Print Docker container status."""
    if status and status.get("running"):
        console.print(Panel(
            f"[green]● Running[/green]\n"
            f"  Container: [cyan]{name}[/cyan]\n"
            f"  PID: {status.get('pid', 'N/A')}\n"
            f"  Started: {status.get('started_at', 'N/A')}",
            title="[bold]Docker Container Status[/bold]",
            border_style="green",
        ))
    elif status:
        console.print(Panel(
            f"[yellow]● {status.get('status', 'Unknown')}[/yellow]\n"
            f"  Container: [cyan]{name}[/cyan]",
            title="[bold]Docker Container Status[/bold]",
            border_style="yellow",
        ))
    else:
        console.print(Panel(
            f"[dim]● Not running[/dim]\n"
            f"  Container: [cyan]{name}[/cyan]",
            title="[bold]Docker Container Status[/bold]",
            border_style="dim",
        ))


def print_api_status(vllm_status: dict | None, ngrok_status: dict | None) -> None:
    """Print API and tunnel status."""
    lines = []

    if vllm_status:
        lines.append(f"[green]● vLLM Server:[/green] Running")
        if "pids" in vllm_status:
            lines.append(f"  PIDs: {', '.join(vllm_status['pids'])}")
    else:
        lines.append("[dim]● vLLM Server: Not running[/dim]")

    if ngrok_status and ngrok_status.get("tunnels"):
        for t in ngrok_status["tunnels"]:
            url = t.get("public_url", "N/A")
            lines.append(f"[green]● ngrok Tunnel:[/green] {url}")
    else:
        lines.append("[dim]● ngrok Tunnel: Not active[/dim]")

    console.print(Panel(
        "\n".join(lines),
        title="[bold]API Status[/bold]",
        border_style="cyan",
    ))


def print_startup_dashboard(gpus: list, driver_map: dict, vllm_cfg, readiness: dict) -> None:
    """Print the full system dashboard shown on every startup.

    Args:
        gpus: List of detected GPUInfo objects.
        driver_map: Dict mapping gpu.index -> list of DriverOption for that GPU.
        vllm_cfg: VLLMConfig calculated for the GPUs.
        readiness: Dict with readiness checks (keys: vllm_ready, driver_ok, multi_gpu, issues).
    """
    from rich.layout import Layout
    from rich.rule import Rule

    # ── Section 1: GPU Overview ──
    console.print(Rule("[bold cyan] System Scan [/bold cyan]", style="cyan"))
    console.print()

    from .platform_utils import IS_MACOS, IS_WINDOWS

    if not gpus:
        if IS_MACOS:
            hint = "  Run [cyan]system_profiler SPDisplaysDataType[/cyan] to verify GPU visibility"
        elif IS_WINDOWS:
            hint = "  Check Device Manager or run [cyan]nvidia-smi[/cyan] to verify GPU visibility"
        else:
            hint = ("  Ensure your GPUs are properly seated and visible to the OS.\n"
                    "  Install pciutils if missing: [cyan]sudo apt install pciutils[/cyan]")
        console.print(Panel(
            f"[bold yellow]No GPUs detected![/bold yellow]\n\n{hint}",
            title="[bold red]⚠ GPU Detection Failed[/bold red]",
            border_style="red",
            padding=(1, 2),
        ))
        _print_commands_hint()
        return

    # GPU cards - compact summary per GPU
    for gpu in gpus:
        vendor_color = gpu.vendor_color
        vram_str = f"{gpu.vram_mb:,} MB" if gpu.vram_mb else "[yellow]Unknown[/yellow]"
        driver_str = gpu.driver_version or gpu.driver_in_use or "[red]No driver[/red]"
        temp_str = f"{gpu.temperature_c}°C" if gpu.temperature_c is not None else "N/A"
        pcie_str = f"{gpu.pcie_link_speed} {gpu.pcie_link_width}" if gpu.pcie_link_speed else "N/A"
        cc_str = f"sm_{gpu.compute_capability}" if gpu.compute_capability else ""

        # Check driver status for this GPU
        gpu_drivers = driver_map.get(gpu.index, [])
        installed_drivers = [d for d in gpu_drivers if d.is_installed]
        recommended = [d for d in gpu_drivers if d.is_recommended]

        if gpu.driver_in_use or gpu.driver_version:
            driver_status = f"[green]● Active[/green]  {driver_str}"
        else:
            driver_status = "[red]● Missing[/red]  No driver loaded"

        # Build the available drivers line
        if recommended:
            avail_str = f"[yellow]★ Recommended: {recommended[0].package}[/yellow]"
        elif gpu_drivers:
            avail_str = f"[dim]{len(gpu_drivers)} driver(s) available[/dim]"
        else:
            avail_str = "[dim]No drivers found in repos[/dim]"

        # Detect architecture if NVIDIA
        arch_str = ""
        if gpu.vendor == "NVIDIA":
            try:
                from .drivers import detect_nvidia_architecture
                arch = detect_nvidia_architecture(gpu)
                if arch != "unknown":
                    arch_str = f"  [bold]Arch:[/bold]     [bold]{arch.capitalize()}[/bold]\n"
            except ImportError:
                pass

        # Apple Silicon specific card content
        if gpu.vendor == "Apple":
            chip_str = gpu.chip_name or "Apple Silicon"
            cores_str = f"{gpu.gpu_core_count}-core GPU" if gpu.gpu_core_count else "N/A"
            ane_str = f"{gpu.neural_engine_cores}-core Neural Engine" if gpu.neural_engine_cores else ""
            metal_str = gpu.metal_family or "Metal"
            mem_type = "[bold cyan]Unified Memory[/bold cyan]" if gpu.unified_memory else "VRAM"

            card_content = (
                f"  [bold]Chip:[/bold]     [bold]{chip_str}[/bold]\n"
                f"  [bold]{mem_type}:[/bold]  {vram_str}\n"
                f"  [bold]GPU:[/bold]      {cores_str}"
            )
            if ane_str:
                card_content += f"    [bold]ANE:[/bold] {ane_str}"
            card_content += (
                f"\n  [bold]Metal:[/bold]    {metal_str}\n"
                f"  [bold]Driver:[/bold]   {driver_status}\n"
                f"  [bold]Backend:[/bold]  [bold magenta]MLX[/bold magenta] (Apple Metal acceleration)\n"
                f"  [bold]Drivers:[/bold]  {avail_str}"
            )
        else:
            card_content = (
                f"  [bold]VRAM:[/bold]     {vram_str}\n"
                f"  [bold]Driver:[/bold]   {driver_status}\n"
                f"{arch_str}"
                f"  [bold]PCIe:[/bold]     {pcie_str}    [bold]Temp:[/bold] {temp_str}\n"
                f"  [bold]PCI Slot:[/bold] {gpu.pci_slot}"
            )
            if cc_str:
                card_content += f"    [bold]Compute:[/bold] {cc_str}"
            card_content += f"\n  [bold]Drivers:[/bold]  {avail_str}"

        console.print(Panel(
            card_content,
            title=f"[bold {vendor_color}]GPU {gpu.index}: {gpu.vendor}[/bold {vendor_color}] — {gpu.model}",
            border_style=vendor_color,
            padding=(0, 2),
        ))

    # ── Section 2: Multi-GPU Topology ──
    if len(gpus) > 1:
        console.print()
        topo_lines = []
        has_nvlink = any(len(g.peer_gpus) > 0 for g in gpus)

        for gpu in gpus:
            peers = ", ".join(f"GPU {p}" for p in gpu.peer_gpus) if gpu.peer_gpus else "PCIe only"
            numa = f"NUMA {gpu.numa_node}" if gpu.numa_node is not None else "NUMA N/A"
            topo_lines.append(f"  GPU {gpu.index}  ←→  {peers}  ({numa})")

        link_type = "[green]NVLink[/green]" if has_nvlink else "[yellow]PCIe[/yellow]"
        topo_lines.insert(0, f"  Interconnect: {link_type}")

        console.print(Panel(
            "\n".join(topo_lines),
            title=f"[bold]Multi-GPU Topology ({len(gpus)} GPUs)[/bold]",
            border_style="bright_blue",
            padding=(0, 2),
        ))

    # ── Section 3: vLLM Readiness ──
    console.print()
    backend_name = "MLX" if (vllm_cfg and vllm_cfg.backend == "mlx") else "vLLM"
    console.print(Rule(f"[bold magenta] {backend_name} Inference Readiness [/bold magenta]", style="magenta"))
    console.print()

    # Readiness checks
    checks = []
    if readiness.get("driver_ok"):
        checks.append("[green]✓[/green] GPU drivers loaded and active")
    else:
        checks.append("[red]✗[/red] GPU drivers missing or inactive — run [bold]multigpu drivers install --auto[/bold]")

    if readiness.get("multi_gpu"):
        checks.append(f"[green]✓[/green] Multi-GPU detected ({len(gpus)} GPUs) — tensor parallelism enabled")
    elif len(gpus) == 1:
        if any(g.vendor == "Apple" for g in gpus):
            checks.append("[green]✓[/green] Apple Silicon unified GPU — MLX backend")
        else:
            checks.append("[green]✓[/green] Single GPU mode")

    total_vram = sum(g.vram_mb for g in gpus if g.vram_mb)
    if total_vram:
        checks.append(f"[green]✓[/green] Total VRAM: [bold]{total_vram:,} MB ({total_vram // 1024} GB)[/bold]")
    else:
        checks.append("[yellow]⚠[/yellow] VRAM could not be detected")

    if readiness.get("vllm_ready"):
        checks.append("[green]✓[/green] System ready for vLLM inference")
    else:
        checks.append("[yellow]⚠[/yellow] Some issues detected (see below)")

    for issue in readiness.get("issues", []):
        checks.append(f"[yellow]⚠[/yellow] {issue}")

    console.print(Panel(
        "\n".join(checks),
        title="[bold]Readiness Checks[/bold]",
        border_style="green" if readiness.get("vllm_ready") else "yellow",
        padding=(1, 2),
    ))

    # ── Section 4: Optimal vLLM Settings (compact) ──
    console.print()

    settings_table = Table(
        box=box.SIMPLE_HEAVY,
        border_style="magenta",
        show_header=False,
        padding=(0, 2),
        expand=True,
    )
    settings_table.add_column("Key", style="bold cyan", width=28)
    settings_table.add_column("Value", style="white")

    if vllm_cfg.backend == "mlx":
        settings_table.add_row("Backend", "[bold magenta]MLX-LM[/bold magenta] (Apple Metal)")
        settings_table.add_row("Memory Utilization", f"{vllm_cfg.gpu_memory_utilization:.0%}")
        settings_table.add_row("Data Type", vllm_cfg.dtype)
        settings_table.add_row("Max Context Length", str(vllm_cfg.max_model_len or "auto"))
        settings_table.add_row("Max Concurrent Sequences", str(vllm_cfg.max_num_seqs))
        if vllm_cfg.mlx_quantize:
            settings_table.add_row("Recommended Quantization", vllm_cfg.mlx_quantize)
        chip = vllm_cfg.extra_env.get("MULTIGPU_CHIP", "Apple Silicon")
        settings_table.add_row("Chip", chip)
    else:
        settings_table.add_row("Tensor Parallel Size", f"[bold]{vllm_cfg.tensor_parallel_size}[/bold]")
        if vllm_cfg.pipeline_parallel_size > 1:
            settings_table.add_row("Pipeline Parallel Size", str(vllm_cfg.pipeline_parallel_size))
        settings_table.add_row("GPU Memory Utilization", f"{vllm_cfg.gpu_memory_utilization:.0%}")
        settings_table.add_row("Data Type", vllm_cfg.dtype)
        settings_table.add_row("Max Model Length", str(vllm_cfg.max_model_len or "auto"))
        settings_table.add_row("Max Concurrent Sequences", str(vllm_cfg.max_num_seqs))
        settings_table.add_row("Prefix Caching", "Enabled" if vllm_cfg.enable_prefix_caching else "Disabled")
        if vllm_cfg.cuda_visible_devices:
            settings_table.add_row("CUDA Visible Devices", vllm_cfg.cuda_visible_devices)

    title = "[bold magenta]Optimal MLX Settings[/bold magenta]" if vllm_cfg.backend == "mlx" else "[bold magenta]Optimal vLLM Settings[/bold magenta]"
    console.print(Panel(
        settings_table,
        title=title,
        border_style="magenta",
    ))

    # Recommendations
    if vllm_cfg.recommendations:
        console.print()
        rec_lines = [f"  [green]→[/green] {r}" for r in vllm_cfg.recommendations[:5]]
        console.print(Panel(
            "\n".join(rec_lines),
            title="[bold green]Recommendations[/bold green]",
            border_style="green",
            padding=(0, 1),
        ))

    # Warnings
    if vllm_cfg.warnings:
        console.print()
        for w in vllm_cfg.warnings:
            console.print(f"  [bold yellow]⚠[/bold yellow]  {w}")

    # ── Section 5: Quick Commands ──
    _print_commands_hint()


def _print_commands_hint() -> None:
    """Print the quick commands reference."""
    from .platform_utils import IS_MACOS, IS_WINDOWS

    console.print()
    if IS_MACOS:
        console.print(Panel(
            "  [cyan]multigpu detect[/cyan]                   Detect Apple Silicon GPU & Metal\n"
            "  [cyan]multigpu drivers[/cyan]                  Check Metal & MLX framework status\n"
            "  [cyan]multigpu drivers install --auto[/cyan]   Install/upgrade MLX stack\n"
            "  [cyan]multigpu vllm launch <model>[/cyan]      Generate MLX-LM launch command\n"
            "  [cyan]multigpu vllm script <model>[/cyan]      Save MLX-LM launch script\n"
            "  [cyan]multigpu mlx run <model>[/cyan]          Run MLX-LM server natively\n"
            "  [cyan]multigpu optimize[/cyan]                 Apply macOS optimizations\n"
            "  [cyan]multigpu status[/cyan]                   Full system status dashboard",
            title="[bold]Quick Commands[/bold]",
            border_style="dim",
            padding=(0, 1),
        ))
    else:
        console.print(Panel(
            "  [cyan]multigpu drivers install --auto[/cyan]   Auto-install best GPU driver\n"
            "  [cyan]multigpu vllm launch <model>[/cyan]      Generate optimized launch command\n"
            "  [cyan]multigpu vllm script <model>[/cyan]      Save launch script to file\n"
            "  [cyan]multigpu docker run <model>[/cyan]       Run vLLM in Docker with all GPUs\n"
            "  [cyan]multigpu optimize[/cyan]                 Apply system-level optimizations\n"
            "  [cyan]multigpu api set-key --generate[/cyan]   Generate API authentication key\n"
            "  [cyan]multigpu status[/cyan]                   Full system status dashboard",
            title="[bold]Quick Commands[/bold]",
            border_style="dim",
            padding=(0, 1),
        ))
    console.print()


def confirm(message: str) -> bool:
    """Ask for confirmation."""
    return console.input(f"  {message} [bold]\\[y/N][/bold] ").strip().lower() in ("y", "yes")


def prompt(message: str, default: str = "") -> str:
    """Prompt for input."""
    suffix = f" [dim]({default})[/dim]" if default else ""
    result = console.input(f"  {message}{suffix}: ").strip()
    return result or default


def print_success(message: str) -> None:
    console.print(f"  [bold green]✓[/bold green] {message}")


def print_error(message: str) -> None:
    console.print(f"  [bold red]✗[/bold red] {message}")


def print_warning(message: str) -> None:
    console.print(f"  [bold yellow]⚠[/bold yellow] {message}")


def print_info(message: str) -> None:
    console.print(f"  [cyan]ℹ[/cyan] {message}")

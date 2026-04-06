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
[dim]  GPU Driver Manager & vLLM Optimizer for Ubuntu[/dim]
"""

BANNER_SMALL = "[bold cyan]◆ MultiGPU[/bold cyan] [dim]— GPU Driver Manager & vLLM Optimizer[/dim]"


def print_banner(small: bool = False) -> None:
    """Print the application banner."""
    if small:
        console.print(BANNER_SMALL)
        console.print()
    else:
        console.print(BANNER)


def print_gpu_table(gpus: list) -> None:
    """Print a rich table of detected GPUs."""
    if not gpus:
        console.print(Panel(
            "[yellow]No GPUs detected.[/yellow]\n"
            "Make sure lspci is installed: [cyan]sudo apt install pciutils[/cyan]",
            title="[bold]GPU Detection[/bold]",
            border_style="yellow",
        ))
        return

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
    table.add_column("VRAM", width=10, justify="right")
    table.add_column("Driver", width=14)
    table.add_column("PCIe", width=12)
    table.add_column("Temp", width=6, justify="right")
    table.add_column("PCI Slot", width=14)

    for gpu in gpus:
        vendor_text = Text(gpu.vendor, style=f"bold {gpu.vendor_color}")
        vram = f"{gpu.vram_mb:,} MB" if gpu.vram_mb else "N/A"
        driver = gpu.driver_version or gpu.driver_in_use or "N/A"
        pcie = f"{gpu.pcie_link_speed} {gpu.pcie_link_width}" if gpu.pcie_link_speed else "N/A"
        temp = f"{gpu.temperature_c}°C" if gpu.temperature_c is not None else "N/A"

        table.add_row(
            str(gpu.index),
            vendor_text,
            gpu.model,
            vram,
            driver,
            pcie,
            temp,
            gpu.pci_slot,
        )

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

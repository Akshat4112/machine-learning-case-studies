#!/usr/bin/env python3
"""Execute explicitly selected notebooks in the current Python environment.

CI discovers only paths in the curated allowlist, then checks their smoke metadata.
Excluded historical notebooks are never parsed by discovery or explicit runs.
No datasets are downloaded by this runner. Benchmark mode is explicit and
only accepts one or more notebook paths; notebook-level data rules still apply.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import tempfile

import nbformat
from nbclient import NotebookClient
from jupyter_client.kernelspec import KernelSpecManager

try:
    from .check_release_readiness import CURATED
    from .check_release_rights import MAX_NOTEBOOK_BYTES
except ImportError:  # Direct CLI invocation.
    from check_release_readiness import CURATED
    from check_release_rights import MAX_NOTEBOOK_BYTES

ROOT = Path(__file__).resolve().parents[1]


def resolve_curated_notebook(path: Path, root: Path = ROOT) -> Path:
    """Refuse unknown and excluded paths before opening notebook bytes."""
    root = root.resolve()
    candidate = root / path
    resolved = candidate.resolve()
    if (candidate.is_symlink() or not resolved.is_relative_to(root)
            or resolved.relative_to(root).as_posix() not in CURATED):
        raise ValueError("Notebook must be an explicitly curated, regular source path")
    if not resolved.is_file() or resolved.stat().st_size > MAX_NOTEBOOK_BYTES:
        raise ValueError("Curated notebook missing or exceeds the source size limit")
    return resolved


def select_notebooks(group: str | None, explicit: list[Path] | None,
                     root: Path = ROOT) -> list[Path]:
    """Select from known paths without globbing or reading arbitrary notebooks."""
    paths = (sorted(Path(name) for name, assigned in CURATED.items()
                    if assigned == group) if group else list(explicit or []))
    if not paths:
        raise ValueError("No matching curated notebooks")
    return [resolve_curated_notebook(path, root) for path in paths]


def read_curated_notebook(path: Path, root: Path = ROOT):
    path = resolve_curated_notebook(path, root)
    notebook = nbformat.read(path, as_version=4)
    name = path.relative_to(root.resolve()).as_posix()
    if notebook.metadata.get("ml_case_studies", {}).get("smoke") != CURATED[name]:
        raise ValueError("Curated notebook smoke metadata does not match its assigned group")
    return notebook


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    choose = parser.add_mutually_exclusive_group(required=True)
    choose.add_argument("--group", choices=("core", "neural"))
    choose.add_argument("--notebook", action="append", type=Path)
    parser.add_argument("--mode", choices=("smoke", "benchmark"), default="smoke")
    parser.add_argument("--timeout", type=int, default=120)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "artifacts" / "notebooks")
    args = parser.parse_args()
    if args.group and args.mode != "smoke":
        parser.error("Benchmark mode requires explicit --notebook path(s)")
    if args.timeout <= 0:
        parser.error("timeout must be positive")
    os.environ["ML_CASE_MODE"] = "full" if args.mode == "benchmark" else "smoke"
    os.environ.setdefault("MPLBACKEND", "Agg")
    os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "1")
    os.environ.setdefault("TF_NUM_INTEROP_THREADS", "1")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    try:
        notebooks = select_notebooks(args.group, args.notebook)
    except ValueError as exc:
        parser.error(str(exc))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as temp:
        kernel_dir = Path(temp) / "kernels" / "ml-case-studies"
        kernel_dir.mkdir(parents=True)
        (kernel_dir / "kernel.json").write_text(json.dumps({
            "argv": [sys.executable, "-m", "ipykernel_launcher", "-f", "{connection_file}"],
            "display_name": "ML case studies", "language": "python"
        }), encoding="utf-8")
        manager = KernelSpecManager(kernel_dirs=[str(kernel_dir.parent)], ensure_native_kernel=False)
        for path in notebooks:
            try:
                nb = read_curated_notebook(path)
            except ValueError as exc:
                parser.error(str(exc))
            print(f"Executing {path.relative_to(ROOT)} ({args.mode})", flush=True)
            client = NotebookClient(
                nb, timeout=args.timeout, kernel_name="ml-case-studies", allow_errors=False,
                resources={"metadata": {"path": str(ROOT)}})
            # Pass the exact interpreter via a temporary kernel spec, never a global
            # kernel or implicit default interpreter.
            from jupyter_client import AsyncKernelManager
            client.km = AsyncKernelManager(kernel_name="ml-case-studies", kernel_spec_manager=manager)
            client.owns_km = True
            client.execute()
            destination = args.output_dir / path.name
            if destination.resolve() == path:
                parser.error("Refusing to overwrite source notebook")
            nbformat.write(nb, destination)
            print(f"PASS {path.name} -> {destination}", flush=True)


if __name__ == "__main__":
    main()

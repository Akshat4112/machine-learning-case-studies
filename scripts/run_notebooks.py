#!/usr/bin/env python3
"""Execute explicitly selected notebooks in the current Python environment.

CI discovers only notebooks that opt in via ml_case_studies.smoke metadata.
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

ROOT = Path(__file__).resolve().parents[1]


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
    if args.group:
        notebooks = [path for path in sorted(ROOT.glob("*.ipynb"))
                     if nbformat.read(path, as_version=4).metadata.get("ml_case_studies", {}).get("smoke") == args.group]
        if not notebooks and args.group == "neural":
            parser.error("No notebooks have opted in to neural smoke; update CI after the first neural case")
    else:
        notebooks = [(ROOT / path).resolve() for path in args.notebook]
    if not notebooks:
        parser.error("No matching notebooks")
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
            if not path.is_relative_to(ROOT) or not path.is_file() or path.suffix != ".ipynb":
                parser.error("Notebook must be an existing path inside the repository")
            print(f"Executing {path.relative_to(ROOT)} ({args.mode})", flush=True)
            nb = nbformat.read(path, as_version=4)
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

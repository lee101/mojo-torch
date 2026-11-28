"""Build and run generated Mojo projects from Python."""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Sequence

import numpy as np

from .weights import read_outputs, write_inputs


def find_mojo() -> str:
    env = os.environ.get("MOJO")
    if env:
        return env
    cand = Path.home() / ".venvs" / "mojo" / "bin" / "mojo"
    if cand.exists():
        return str(cand)
    w = shutil.which("mojo")
    if w:
        return w
    raise FileNotFoundError("mojo not found: set $MOJO or put mojo on PATH")


def build(out_dir: str | Path, name: str = "model", opt: str = "-O3", main: str = "main.mojo",
          extra: Sequence[str] = ()) -> Path:
    out_dir = Path(out_dir).resolve()
    exe = out_dir / name
    cmd = [find_mojo(), "build", opt, "-I", str(out_dir), *extra, str(out_dir / main), "-o", str(exe)]
    r = subprocess.run(cmd, capture_output=True, text=True, cwd=out_dir)
    if r.returncode != 0:
        raise RuntimeError(f"mojo build failed:\n{r.stdout}\n{r.stderr}")
    return exe


def _to_np(x) -> np.ndarray:
    try:
        import torch

        if isinstance(x, torch.Tensor):
            return x.detach().cpu().to(torch.float32).numpy()
    except ImportError:
        pass
    return np.asarray(x, dtype=np.float32)


def run(out_dir: str | Path, name: str, inputs: Sequence, bench_iters: int = 0) -> list[np.ndarray]:
    out_dir = Path(out_dir).resolve()
    exe = out_dir / name
    if not exe.exists():
        build(out_dir, name)
    with tempfile.TemporaryDirectory() as td:
        inp, outp = Path(td) / "in.bin", Path(td) / "out.bin"
        write_inputs(inp, [_to_np(x) for x in inputs])
        cmd = [str(exe), str(out_dir / "weights.bin"), str(inp), str(outp)]
        if bench_iters:
            cmd += ["--bench", str(bench_iters)]
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError(f"model run failed ({r.returncode}):\n{r.stdout}\n{r.stderr}")
        outs = read_outputs(outp)
        if bench_iters:
            run.last_stdout = r.stdout  # type: ignore[attr-defined]
        return outs


def bench(out_dir: str | Path, name: str, inputs: Sequence, iters: int = 100) -> dict:
    run(out_dir, name, inputs, bench_iters=iters)
    m = re.search(r"bench_ms mean ([\d.e+-]+) median ([\d.e+-]+) min ([\d.e+-]+)", run.last_stdout)  # type: ignore[attr-defined]
    if not m:
        raise RuntimeError(f"no bench output: {run.last_stdout}")  # type: ignore[attr-defined]
    return {"mean_ms": float(m.group(1)), "median_ms": float(m.group(2)), "min_ms": float(m.group(3))}

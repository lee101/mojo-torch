"""Autotune the GEMM micro-tile for a generated project.

The GEMM kernel in ``ops/linear.mojo`` is parameterised at compile time by
``MM_MR`` (rows of A per register tile), ``MM_NV`` (SIMD vectors of C
columns per tile) and ``MV_NV`` (vectors per tile for single-row GEMMs such as
batch-1 RNN steps), read from ``tuning.mojo``. This script writes each
candidate into ``tuning.mojo``, builds the project's CLI with Mojo, times the
real model on its example inputs (``example_inputs.bin`` written by the
exporter) and keeps the fastest variant.

    python -m mojo_torch.autotune path/to/project [--iters 200]
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import time
from pathlib import Path

from .runtime import build

DEFAULT_CANDIDATES = [(2, 2), (2, 4), (4, 1), (4, 2), (4, 4), (6, 2), (8, 1), (8, 2)]
MV_CANDIDATES = [2, 4, 8]


def write_tuning(out_dir: Path, mr: int, nv: int, note: str = "", mv: int = 8) -> None:
    (Path(out_dir) / "tuning.mojo").write_text(
        "# Kernel tuning parameters (written by mojo_torch.autotune).\n"
        + (f"# {note}\n" if note else "")
        + f"comptime MM_MR = {mr}  # rows of A per GEMM micro-tile\n"
        + f"comptime MM_NV = {nv}  # SIMD vectors of B/C columns per GEMM micro-tile\n"
        + f"comptime MV_NV = {mv}  # SIMD vectors per tile for single-row (mat-vec) GEMMs\n"
    )


def _bench(exe: Path, out_dir: Path, iters: int) -> dict:
    out = out_dir / ".autotune_out.bin"
    r = subprocess.run([str(exe), str(out_dir / "weights.bin"), str(out_dir / "example_inputs.bin"),
                        str(out), "--bench", str(iters)], capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(r.stderr)
    m = re.search(r"bench_ms mean ([\d.e+-]+) median ([\d.e+-]+) min ([\d.e+-]+)", r.stdout)
    out.unlink(missing_ok=True)
    return {"mean_ms": float(m.group(1)), "median_ms": float(m.group(2)), "min_ms": float(m.group(3))}


def autotune(out_dir, candidates=DEFAULT_CANDIDATES, iters: int = 200, name: str = "model",
             metric: str = "median_ms", verbose: bool = True, mv_candidates=MV_CANDIDATES) -> dict:
    out_dir = Path(out_dir).resolve()
    if not (out_dir / "example_inputs.bin").exists():
        raise FileNotFoundError("example_inputs.bin missing (re-export with mojo_torch.export)")
    results = []

    def trial(mr, nv, mv):
        write_tuning(out_dir, mr, nv, mv=mv)
        t0 = time.time()
        exe = build(out_dir, f".autotune_{mr}x{nv}x{mv}")
        res = _bench(exe, out_dir, iters)
        exe.unlink(missing_ok=True)
        res.update({"MM_MR": mr, "MM_NV": nv, "MV_NV": mv, "build_s": round(time.time() - t0, 1)})
        results.append(res)
        if verbose:
            print(f"MR={mr} NV={nv} MV_NV={mv}: median {res['median_ms']:.4f} ms  min {res['min_ms']:.4f} ms",
                  flush=True)
        return res

    # stage 1: the multi-row tile; stage 2: the single-row (mat-vec) tile
    for mr, nv in candidates:
        trial(mr, nv, 8)
    b1 = min(results, key=lambda r: r[metric])
    for mv in mv_candidates:
        if mv != 8:
            trial(b1["MM_MR"], b1["MM_NV"], mv)
    best = min(results, key=lambda r: r[metric])
    write_tuning(out_dir, best["MM_MR"], best["MM_NV"], mv=best["MV_NV"],
                 note=f"autotuned: {metric} {best[metric]:.4f} ms over {len(results)} candidates")
    build(out_dir, name)
    report = {"best": best, "metric": metric, "iters": iters, "results": results}
    (out_dir / "autotune.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("project")
    ap.add_argument("--iters", type=int, default=200)
    ap.add_argument("--name", default=None, help="binary name (default: manifest name)")
    ap.add_argument("--candidates", default=None, help="e.g. '4x2,8x1,2x4'")
    args = ap.parse_args()
    name = args.name
    if name is None:
        name = json.loads((Path(args.project) / "manifest.json").read_text())["name"]
    cands = DEFAULT_CANDIDATES
    if args.candidates:
        cands = [tuple(int(v) for v in c.split("x")) for c in args.candidates.split(",")]
    rep = autotune(args.project, cands, args.iters, name)
    print("best:", rep["best"])


if __name__ == "__main__":
    main()

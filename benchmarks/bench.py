"""Latency of exported Mojo models vs PyTorch eager on CPU (batch-1 style inputs).

    python benchmarks/bench.py [--iters 200] [--out benchmarks/results.json]

For each model: export with mojo-torch, build with `mojo build -O3`, time
`Model.forward` inside the Mojo binary (perf_counter_ns around forward, input
already in memory) and time `model(*inputs)` in PyTorch under
torch.inference_mode() with 1 thread and with the default thread count.
Reports median and min over `iters` runs; also checks max abs error.
"""
import argparse
import json
import platform
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
import mojo_torch  # noqa: E402
from models import AttnBlock, ConvNet1d, ConvNet2d, GRUNet, LSTMNet, MLP  # noqa: E402

MODELS = {
    "mlp": (MLP, lambda: (torch.randn(1, 64),)),
    "conv1d_kws": (ConvNet1d, lambda: (torch.randn(1, 40, 100),)),
    "conv2d": (ConvNet2d, lambda: (torch.randn(1, 3, 16, 16),)),
    "gru": (GRUNet, lambda: (torch.randn(1, 100, 40),)),
    "lstm": (LSTMNet, lambda: (torch.randn(50, 1, 20),)),
    "attention": (AttnBlock, lambda: (torch.randn(1, 32, 64),)),
}


def torch_time(model, inputs, iters, threads):
    torch.set_num_threads(threads)
    with torch.inference_mode():
        for _ in range(10):
            model(*inputs)
        ts = []
        for _ in range(iters):
            t0 = time.perf_counter_ns()
            model(*inputs)
            ts.append((time.perf_counter_ns() - t0) / 1e6)
    return statistics.median(ts), min(ts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--iters", type=int, default=200)
    ap.add_argument("--out", default=str(ROOT / "benchmarks/results.json"))
    ap.add_argument("--only", default=None)
    args = ap.parse_args()
    default_threads = torch.get_num_threads()
    rows = []
    for name, (cls, mk) in MODELS.items():
        if args.only and name not in args.only.split(","):
            continue
        torch.manual_seed(0)
        model = cls().eval()
        inputs = mk()
        res = mojo_torch.export(model, inputs, ROOT / "bench_out" / name, name=name)
        res.build()
        outs = res.run(*inputs)
        with torch.no_grad():
            ref = model(*inputs)
        ref = (ref,) if isinstance(ref, torch.Tensor) else ref
        err = max(float(np.abs(o - r.numpy()).max()) for o, r in zip(outs, ref))
        mj = res.bench(*inputs, iters=args.iters)
        t1_med, t1_min = torch_time(model, inputs, args.iters, 1)
        tn_med, tn_min = torch_time(model, inputs, args.iters, default_threads)
        row = {"model": name, "params": res.manifest["parameters"], "op_lines": res.manifest["op_source_lines"],
               "max_abs_err": err, "mojo_median_ms": mj["median_ms"], "mojo_min_ms": mj["min_ms"],
               "torch1_median_ms": t1_med, "torch1_min_ms": t1_min,
               "torchN_median_ms": tn_med, "torchN_min_ms": tn_min}
        rows.append(row)
        print(json.dumps(row), flush=True)
    meta = {"machine": platform.machine(), "platform": platform.platform(), "torch": torch.__version__,
            "torch_threads_default": default_threads, "iters": args.iters}
    Path(args.out).write_text(json.dumps({"meta": meta, "rows": rows}, indent=2) + "\n")
    print("\n| model | params | Mojo median (min) ms | PyTorch 1-thread median (min) ms | PyTorch "
          f"{default_threads}-thread median (min) ms | max abs err |")
    print("|---|---|---|---|---|---|")
    for r in rows:
        print(f"| {r['model']} | {r['params']:,} | {r['mojo_median_ms']:.3f} ({r['mojo_min_ms']:.3f}) | "
              f"{r['torch1_median_ms']:.3f} ({r['torch1_min_ms']:.3f}) | {r['torchN_median_ms']:.3f} "
              f"({r['torchN_min_ms']:.3f}) | {r['max_abs_err']:.1e} |")


if __name__ == "__main__":
    main()

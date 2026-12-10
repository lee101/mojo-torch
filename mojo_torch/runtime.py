"""Build and run generated Mojo projects (CLI and zero-copy C-ABI shared libs) from Python."""
from __future__ import annotations

import ctypes
import json
import os
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Sequence

import numpy as np

from .weights import read_outputs, write_inputs

_MT_MAX_RANK = 8
_MT_ABI_VERSION = 1


def find_mojo() -> str:
    env = os.environ.get("MOJO")
    if env:
        return env
    w = shutil.which("mojo")
    if w:
        return w
    conda_prefix = os.environ.get("CONDA_PREFIX")
    if conda_prefix:
        cand = Path(conda_prefix) / "bin" / "mojo"
        if cand.exists():
            return str(cand)
    cand = Path.home() / ".venvs" / "mojo" / "bin" / "mojo"
    if cand.exists():
        return str(cand)
    raise FileNotFoundError("mojo not found: set $MOJO or put mojo on PATH")


def shared_lib_filename(name: str) -> str:
    if name.endswith((".so", ".dylib")):
        return name
    ext = ".dylib" if sys.platform == "darwin" else ".so"
    return f"lib{name}{ext}"


def _mojo_env_and_includes(mojo_bin: str) -> tuple[dict[str, str], list[str]]:
    env = os.environ.copy()
    # CPU builds must never touch host GPUs.
    env["CUDA_VISIBLE_DEVICES"] = ""

    prefixes: list[Path] = []
    p_raw = Path(mojo_bin).parent.parent
    prefixes.append(p_raw)
    try:
        p_res = Path(mojo_bin).resolve().parent.parent
        if p_res != p_raw:
            prefixes.append(p_res)
    except OSError:
        pass
    mod_home = env.get("MODULAR_HOME")
    if mod_home:
        prefixes.append(Path(mod_home).parent.parent)

    if not mod_home:
        for pref in prefixes:
            cand = pref / "share" / "max"
            if cand.is_dir():
                env["MODULAR_HOME"] = str(cand)
                break

    inc_flags: list[str] = []
    for pref in prefixes:
        lib_mojo = pref / "lib" / "mojo"
        if lib_mojo.is_dir():
            inc_flags = ["-I", str(lib_mojo)]
            break
    return env, inc_flags


def build(
    out_dir: str | Path,
    name: str = "model",
    opt: str = "-O3",
    main: str | None = None,
    extra: Sequence[str] = (),
    shared_lib: bool = False,
    target_cpu: str | None = None,
) -> Path:
    out_dir = Path(out_dir).resolve()
    if main is not None:
        src_file = main
    elif shared_lib:
        if (out_dir / "c_api.mojo").exists():
            src_file = "c_api.mojo"
        elif (out_dir / "c_api_train.mojo").exists():
            src_file = "c_api_train.mojo"
        else:
            src_file = "c_api.mojo"
    else:
        src_file = "main.mojo"
    out_path = out_dir / (shared_lib_filename(name) if shared_lib else name)
    mojo_bin = find_mojo()
    env, inc_flags = _mojo_env_and_includes(mojo_bin)
    cmd = [mojo_bin, "build", opt, "--num-threads=1"]
    if shared_lib:
        cmd += ["--emit", "shared-lib"]
    if target_cpu:
        cmd += ["--target-cpu", target_cpu]
    cmd += ["-I", str(out_dir), *inc_flags, *extra, str(out_dir / src_file), "-o", str(out_path)]
    r = subprocess.run(cmd, capture_output=True, text=True, cwd=out_dir, env=env)
    if r.returncode != 0:
        raise RuntimeError(f"mojo build failed:\n{r.stdout}\n{r.stderr}")
    return out_path


def _to_np(x) -> np.ndarray:
    try:
        import torch

        if isinstance(x, torch.Tensor):
            return np.ascontiguousarray(x.detach().cpu().to(torch.float32).numpy(), dtype=np.float32)
    except ImportError:
        pass
    return np.ascontiguousarray(np.asarray(x, dtype=np.float32), dtype=np.float32)


def run(out_dir: str | Path, name: str, inputs: Sequence, bench_iters: int = 0) -> list[np.ndarray]:
    out_dir = Path(out_dir).resolve()
    exe = out_dir / name
    if not exe.exists():
        build(out_dir, name)
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = ""
    with tempfile.TemporaryDirectory() as td:
        inp, outp = Path(td) / "in.bin", Path(td) / "out.bin"
        write_inputs(inp, [_to_np(x) for x in inputs])
        cmd = [str(exe), str(out_dir / "weights.bin"), str(inp), str(outp)]
        if bench_iters:
            cmd += ["--bench", str(bench_iters)]
        r = subprocess.run(cmd, capture_output=True, text=True, env=env)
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


class SharedLibModel:
    """In-process zero-copy C-ABI wrapper around a compiled mojo-torch shared library."""

    def __init__(
        self,
        lib_path: str | Path,
        manifest: dict,
        weights_path: str | Path | None = None,
        weights: Sequence | dict | None = None,
        *,
        _lib: ctypes.CDLL | None = None,
        _handle: int = 0,
    ):
        self.lib_path = Path(lib_path).resolve()
        self.manifest = manifest
        self._handle: int = 0
        self._lib = _lib if _lib is not None else ctypes.CDLL(str(self.lib_path))
        if _lib is None:
            self._bind_symbols()

        abi = int(self._lib.mt_abi_version())
        if abi != _MT_ABI_VERSION:
            raise RuntimeError(f"incompatible mojo-torch C-ABI version {abi} (expected {_MT_ABI_VERSION})")

        self._input_specs: list[dict] = list(manifest.get("inputs", []))
        self._output_specs: list[dict] = list(manifest.get("outputs", []))
        self._weight_specs: list[dict] = list(manifest.get("weights", []))
        self._n_inputs = len(self._input_specs)
        self._n_outputs = len(self._output_specs)
        self._n_weights = len(self._weight_specs)

        self._static_out_shapes: list[tuple[int, ...] | None] = []
        self._dyn_caps: list[int] = []
        for ospec in self._output_specs:
            sh = ospec["shape"]
            if all(isinstance(d, int) for d in sh):
                tup = tuple(int(d) for d in sh)
                self._static_out_shapes.append(tup)
                self._dyn_caps.append(int(np.prod(tup)) if tup else 1)
            else:
                self._static_out_shapes.append(None)
                self._dyn_caps.append(256)

        # Reusable small ctypes buffers for low-overhead calls.
        self._c_in_ptrs = (ctypes.c_int64 * max(self._n_inputs, 1))()
        self._c_in_ranks = (ctypes.c_int64 * max(self._n_inputs, 1))()
        self._c_out_ptrs = (ctypes.c_int64 * max(self._n_outputs, 1))()
        self._c_out_caps = (ctypes.c_int64 * max(self._n_outputs, 1))()
        self._c_out_ranks = (ctypes.c_int64 * max(self._n_outputs, 1))()
        self._c_out_shapes = (ctypes.c_int64 * max(self._n_outputs * _MT_MAX_RANK, 1))()

        if _handle:
            self._handle = int(_handle)
            return

        handle_out = ctypes.c_int64(0)
        if weights is not None:
            arrs = self._prepare_weight_arrays(weights, allow_partial=False)
            w_ptrs = (ctypes.c_int64 * max(self._n_weights, 1))()
            w_numels = (ctypes.c_int64 * max(self._n_weights, 1))()
            for i, a in enumerate(arrs):
                w_ptrs[i] = int(a.ctypes.data)
                w_numels[i] = int(a.size)
            rc = int(
                self._lib.mt_create_from_ptrs(
                    ctypes.addressof(w_ptrs) if self._n_weights else 0,
                    ctypes.addressof(w_numels) if self._n_weights else 0,
                    self._n_weights,
                    ctypes.addressof(handle_out),
                )
            )
            if rc != 0:
                raise RuntimeError(f"mt_create_from_ptrs failed with error code {rc}")
        else:
            if weights_path is None:
                default_w = self.lib_path.parent / "weights.bin"
                weights_path = default_w if default_w.exists() else ""
            wbytes = str(weights_path).encode("utf-8")
            if wbytes:
                wbuf = ctypes.create_string_buffer(wbytes, len(wbytes))
                waddr = ctypes.addressof(wbuf)
            else:
                wbuf = None
                waddr = 0
            rc = int(self._lib.mt_create(waddr, len(wbytes), ctypes.addressof(handle_out)))
            _ = wbuf
            if rc != 0:
                raise RuntimeError(f"mt_create failed with error code {rc} (weights_path={weights_path!r})")
        self._handle = int(handle_out.value)

    @classmethod
    def from_dir(
        cls,
        out_dir: str | Path,
        name: str | None = None,
        *,
        weights_path: str | Path | None = None,
        weights: Sequence | dict | None = None,
    ) -> "SharedLibModel":
        """Load a pre-compiled inference shared library from an exported directory."""
        d = Path(out_dir).resolve()
        manifest = json.loads((d / "manifest.json").read_text())
        lib_name = name if name is not None else manifest["name"]
        lp = d / shared_lib_filename(lib_name)
        wp = weights_path if weights_path is not None else (d / "weights.bin")
        return cls(lp, manifest, weights_path=wp, weights=weights)

    def clone_handle(
        self,
        *,
        weights: Sequence | dict | None = None,
        weights_path: str | Path | None = None,
    ) -> "SharedLibModel":
        """Create an independent handle sharing the loaded `.so` with zero shared mutable state."""
        self._ensure_open()
        if weights is not None or weights_path is not None:
            return SharedLibModel(
                self.lib_path, self.manifest, weights_path=weights_path, weights=weights, _lib=self._lib
            )
        handle_out = ctypes.c_int64(0)
        rc = int(self._lib.mt_clone(self._handle, ctypes.addressof(handle_out)))
        if rc != 0:
            raise RuntimeError(f"mt_clone failed with error code {rc}")
        return SharedLibModel(
            self.lib_path, self.manifest, _lib=self._lib, _handle=int(handle_out.value)
        )

    def _bind_symbols(self) -> None:
        i64 = ctypes.c_int64
        i32 = ctypes.c_int32
        self._lib.mt_abi_version.argtypes = []
        self._lib.mt_abi_version.restype = i32

        self._lib.mt_create.argtypes = [i64, i64, i64]
        self._lib.mt_create.restype = i32

        self._lib.mt_create_from_ptrs.argtypes = [i64, i64, i64, i64]
        self._lib.mt_create_from_ptrs.restype = i32

        self._lib.mt_destroy.argtypes = [i64]
        self._lib.mt_destroy.restype = i32

        if hasattr(self._lib, "mt_clone"):
            self._lib.mt_clone.argtypes = [i64, i64]
            self._lib.mt_clone.restype = i32

        self._lib.mt_set_weights.argtypes = [i64, i64, i64, i64]
        self._lib.mt_set_weights.restype = i32

        self._lib.mt_get_weights.argtypes = [i64, i64, i64, i64]
        self._lib.mt_get_weights.restype = i32

        self._lib.mt_forward.argtypes = [i64, i64, i64, i64, i64, i64, i64, i64, i64, i64]
        self._lib.mt_forward.restype = i32

    def _ensure_open(self) -> None:
        if not self._handle:
            raise RuntimeError("SharedLibModel is closed")

    def close(self) -> None:
        h = getattr(self, "_handle", 0)
        if h:
            self._handle = 0
            self._lib.mt_destroy(h)

    def __enter__(self) -> "SharedLibModel":
        self._ensure_open()
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def _pack_inputs(self, inputs: Sequence) -> tuple[list[np.ndarray], ctypes.Array]:
        if len(inputs) != self._n_inputs:
            raise ValueError(f"expected {self._n_inputs} inputs, got {len(inputs)}")
        arrs = [_to_np(x) for x in inputs]
        dims: list[int] = []
        for i, a in enumerate(arrs):
            self._c_in_ptrs[i] = int(a.ctypes.data)
            self._c_in_ranks[i] = int(a.ndim)
            dims.extend(int(d) for d in a.shape)
        c_shapes = (ctypes.c_int64 * max(len(dims), 1))(*dims) if dims else (ctypes.c_int64 * 1)(0)
        return arrs, c_shapes

    def _alloc_outputs(self) -> list[np.ndarray]:
        outs: list[np.ndarray] = []
        for k in range(self._n_outputs):
            sh = self._static_out_shapes[k]
            if sh is not None:
                arr = np.empty(sh, dtype=np.float32)
            else:
                arr = np.empty((self._dyn_caps[k],), dtype=np.float32)
            outs.append(arr)
            self._c_out_ptrs[k] = int(arr.ctypes.data)
            self._c_out_caps[k] = int(arr.size)
        return outs

    def _actual_output_shape(self, k: int) -> tuple[int, ...]:
        rk = int(self._c_out_ranks[k])
        base = k * _MT_MAX_RANK
        return tuple(int(self._c_out_shapes[base + d]) for d in range(rk))

    def __call__(self, *inputs) -> list[np.ndarray]:
        self._ensure_open()
        in_arrs, c_in_shapes = self._pack_inputs(inputs)
        out_arrs = self._alloc_outputs()

        in_ptrs_addr = ctypes.addressof(self._c_in_ptrs) if self._n_inputs else 0
        in_ranks_addr = ctypes.addressof(self._c_in_ranks) if self._n_inputs else 0
        in_shapes_addr = ctypes.addressof(c_in_shapes) if self._n_inputs else 0
        out_ptrs_addr = ctypes.addressof(self._c_out_ptrs) if self._n_outputs else 0
        out_caps_addr = ctypes.addressof(self._c_out_caps) if self._n_outputs else 0
        out_ranks_addr = ctypes.addressof(self._c_out_ranks) if self._n_outputs else 0
        out_shapes_addr = ctypes.addressof(self._c_out_shapes) if self._n_outputs else 0

        rc = int(
            self._lib.mt_forward(
                self._handle,
                in_ptrs_addr,
                in_ranks_addr,
                in_shapes_addr,
                self._n_inputs,
                out_ptrs_addr,
                out_caps_addr,
                out_ranks_addr,
                out_shapes_addr,
                self._n_outputs,
            )
        )
        if rc == -4:
            # Output buffer too small (dynamic shapes): resize to exact reported shapes and retry once.
            out_arrs = []
            for k in range(self._n_outputs):
                sh = self._actual_output_shape(k)
                arr = np.empty(sh, dtype=np.float32)
                self._dyn_caps[k] = max(int(arr.size), 1)
                out_arrs.append(arr)
                self._c_out_ptrs[k] = int(arr.ctypes.data)
                self._c_out_caps[k] = int(arr.size)
            rc = int(
                self._lib.mt_forward(
                    self._handle,
                    in_ptrs_addr,
                    in_ranks_addr,
                    in_shapes_addr,
                    self._n_inputs,
                    out_ptrs_addr,
                    out_caps_addr,
                    out_ranks_addr,
                    out_shapes_addr,
                    self._n_outputs,
                )
            )
        _ = (in_arrs, c_in_shapes)
        if rc != 0:
            raise RuntimeError(f"mt_forward failed with error code {rc}")

        result: list[np.ndarray] = []
        for k, arr in enumerate(out_arrs):
            if self._static_out_shapes[k] is not None:
                result.append(arr)
            else:
                sh = self._actual_output_shape(k)
                n = int(np.prod(sh)) if sh else 1
                self._dyn_caps[k] = max(self._dyn_caps[k], n)
                if arr.shape == sh:
                    result.append(arr)
                else:
                    result.append(arr[:n].reshape(sh).copy())
        return result

    def bench(self, *inputs, iters: int = 200, warmup: int = 10) -> dict:
        self._ensure_open()
        if iters <= 0:
            raise ValueError("iters must be positive")
        # Prime exact output shapes via a single forward call.
        sample_outs = self(*inputs)
        in_arrs, c_in_shapes = self._pack_inputs(inputs)
        out_arrs = [np.empty(o.shape, dtype=np.float32) for o in sample_outs]
        for k, arr in enumerate(out_arrs):
            self._c_out_ptrs[k] = int(arr.ctypes.data)
            self._c_out_caps[k] = int(arr.size)

        in_ptrs_addr = ctypes.addressof(self._c_in_ptrs) if self._n_inputs else 0
        in_ranks_addr = ctypes.addressof(self._c_in_ranks) if self._n_inputs else 0
        in_shapes_addr = ctypes.addressof(c_in_shapes) if self._n_inputs else 0
        out_ptrs_addr = ctypes.addressof(self._c_out_ptrs) if self._n_outputs else 0
        out_caps_addr = ctypes.addressof(self._c_out_caps) if self._n_outputs else 0
        fn = self._lib.mt_forward
        h = self._handle
        ni = self._n_inputs
        no = self._n_outputs

        for _ in range(max(warmup, 0)):
            rc = int(fn(h, in_ptrs_addr, in_ranks_addr, in_shapes_addr, ni, out_ptrs_addr, out_caps_addr, 0, 0, no))
            if rc != 0:
                raise RuntimeError(f"mt_forward failed during warmup with error code {rc}")

        ts_ms: list[float] = []
        for _ in range(iters):
            t0 = time.perf_counter_ns()
            rc = int(fn(h, in_ptrs_addr, in_ranks_addr, in_shapes_addr, ni, out_ptrs_addr, out_caps_addr, 0, 0, no))
            t1 = time.perf_counter_ns()
            if rc != 0:
                raise RuntimeError(f"mt_forward failed during bench with error code {rc}")
            ts_ms.append((t1 - t0) / 1e6)

        _ = (in_arrs, c_in_shapes, out_arrs)
        return {
            "mean_ms": float(sum(ts_ms) / len(ts_ms)),
            "median_ms": float(statistics.median(ts_ms)),
            "min_ms": float(min(ts_ms)),
        }

    def get_weights(self, as_dict: bool = False) -> list[np.ndarray] | dict[str, np.ndarray]:
        self._ensure_open()
        arrs = [np.empty(tuple(w["shape"]), dtype=np.float32) for w in self._weight_specs]
        if self._n_weights > 0:
            w_ptrs = (ctypes.c_int64 * self._n_weights)()
            w_numels = (ctypes.c_int64 * self._n_weights)()
            for i, a in enumerate(arrs):
                w_ptrs[i] = int(a.ctypes.data)
                w_numels[i] = int(a.size)
            rc = int(
                self._lib.mt_get_weights(
                    self._handle,
                    ctypes.addressof(w_ptrs),
                    ctypes.addressof(w_numels),
                    self._n_weights,
                )
            )
            if rc != 0:
                raise RuntimeError(f"mt_get_weights failed with error code {rc}")
        if as_dict:
            return {w["source"]: a for w, a in zip(self._weight_specs, arrs)}
        return arrs

    def _prepare_weight_arrays(self, weights: Sequence | dict, allow_partial: bool) -> list[np.ndarray]:
        if isinstance(weights, dict):
            base = self.get_weights() if (allow_partial and self._handle) else [None] * self._n_weights
            out: list[np.ndarray] = []
            for i, spec in enumerate(self._weight_specs):
                field = spec["field"]
                src = spec["source"]
                exp_shape = tuple(spec["shape"])
                if field in weights:
                    a = _to_np(weights[field])
                elif src in weights:
                    a = _to_np(weights[src])
                elif src.endswith("^T") and src[:-2] in weights:
                    a = np.ascontiguousarray(_to_np(weights[src[:-2]]).T, dtype=np.float32)
                elif base[i] is not None:
                    a = base[i]
                else:
                    raise KeyError(f"missing weight {src!r} (field {field!r})")
                if a.size != (int(np.prod(exp_shape)) if exp_shape else 1):
                    raise ValueError(f"weight {src!r} numel mismatch: got {a.shape}, expected {exp_shape}")
                out.append(a)
            return out

        wlist = list(weights)
        if len(wlist) != self._n_weights:
            raise ValueError(f"expected {self._n_weights} weights, got {len(wlist)}")
        out = []
        for spec, item in zip(self._weight_specs, wlist):
            exp_shape = tuple(spec["shape"])
            a = _to_np(item)
            if a.size != (int(np.prod(exp_shape)) if exp_shape else 1):
                raise ValueError(f"weight {spec['source']!r} numel mismatch: got {a.shape}, expected {exp_shape}")
            out.append(a)
        return out

    def set_weights(self, weights: Sequence | dict) -> None:
        self._ensure_open()
        arrs = self._prepare_weight_arrays(weights, allow_partial=True)
        if self._n_weights == 0:
            return
        w_ptrs = (ctypes.c_int64 * self._n_weights)()
        w_numels = (ctypes.c_int64 * self._n_weights)()
        for i, a in enumerate(arrs):
            w_ptrs[i] = int(a.ctypes.data)
            w_numels[i] = int(a.size)
        rc = int(
            self._lib.mt_set_weights(
                self._handle,
                ctypes.addressof(w_ptrs),
                ctypes.addressof(w_numels),
                self._n_weights,
            )
        )
        _ = arrs
        if rc != 0:
            raise RuntimeError(f"mt_set_weights failed with error code {rc}")

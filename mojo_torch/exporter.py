"""PyTorch -> Mojo project exporter."""
from __future__ import annotations

import json
import operator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
from torch.export.graph_signature import InputKind
from torch.fx import Node

from . import oplib
from .lowering import (CREATION_OPS, HANDLERS, SKIP_OPS, Lowerer, UnsupportedOp, flit)
from .weights import write_tensors


@dataclass
class ExportResult:
    out_dir: Path
    name: str
    manifest: dict = field(default_factory=dict)

    @property
    def binary(self) -> Path:
        return self.out_dir / self.name

    @property
    def shared_lib(self) -> Path:
        from .runtime import shared_lib_filename

        return self.out_dir / shared_lib_filename(self.name)

    def build(self, **kw) -> Path:
        from .runtime import build

        if "target_cpu" not in kw and self.manifest.get("target_cpu"):
            kw["target_cpu"] = self.manifest["target_cpu"]
        return build(self.out_dir, self.name, **kw)

    def load(self, lib_path: str | Path | None = None, weights_path: str | Path | None = None,
             weights=None, build_if_missing: bool = True, **build_kw):
        from .runtime import SharedLibModel

        lp = Path(lib_path) if lib_path is not None else self.shared_lib
        if not lp.exists():
            if not build_if_missing:
                raise FileNotFoundError(f"shared library not found: {lp}")
            if not (self.out_dir / "c_api.mojo").exists():
                raise FileNotFoundError(
                    f"c_api.mojo missing in {self.out_dir}; re-export with emit_shared_lib=True"
                )
            lp = self.build(shared_lib=True, **build_kw)
        wp = weights_path if weights_path is not None else (self.out_dir / "weights.bin")
        return SharedLibModel(lp, self.manifest, weights_path=wp, weights=weights)

    def load_trainable(
        self,
        lib_path: str | Path | None = None,
        weights_path: str | Path | None = None,
        weights=None,
        build_if_missing: bool = True,
        **build_kw,
    ):
        from .train_exporter import TrainableMojoModel

        lp = Path(lib_path) if lib_path is not None else self.shared_lib
        if not lp.exists():
            if not build_if_missing:
                raise FileNotFoundError(f"shared library not found: {lp}")
            if not (self.out_dir / "c_api_train.mojo").exists():
                raise FileNotFoundError(
                    f"c_api_train.mojo missing in {self.out_dir}; export with mojo_torch.export_trainable(...)"
                )
            lp = self.build(shared_lib=True, main="c_api_train.mojo", **build_kw)
        wp = weights_path if weights_path is not None else (self.out_dir / "weights.bin")
        return TrainableMojoModel(lp, self.manifest, weights_path=wp, weights=weights)

    def run(self, *inputs, **kw) -> list[np.ndarray]:
        from .runtime import run

        return run(self.out_dir, self.name, list(inputs), **kw)

    def bench(self, *inputs, iters: int = 100, **kw) -> dict:
        from .runtime import bench

        return bench(self.out_dir, self.name, list(inputs), iters=iters, **kw)


def capture(model: torch.nn.Module, example_inputs: tuple, dynamic_shapes=None, strict: bool = False):
    """torch.export -> functional aten graph (high-level ops kept)."""
    from .rnn_ops import swap_rnns

    model = swap_rnns(model.eval())
    with torch.no_grad():
        ep = torch.export.export(model, tuple(example_inputs), dynamic_shapes=dynamic_shapes, strict=strict)
    # functionalise without decomposing (keeps aten.linear / gru / layer_norm ...)
    ep = ep.run_decompositions({})
    return ep


def _fold_constants(ep, L: Lowerer, user_inputs: list[Node]) -> None:
    """Evaluate every node that does not depend on a user input."""
    gm = ep.graph_module
    for n in gm.graph.nodes:
        if n.op != "call_function" or n in L.const_vals:
            continue
        if n.target in CREATION_OPS or n.target in SKIP_OPS:
            continue
        ins = n.all_input_nodes
        if not ins or not all(i in L.const_vals for i in ins):
            continue
        args = torch.fx.node.map_arg(n.args, lambda a: L.const_vals[a])
        kwargs = torch.fx.node.map_arg(n.kwargs, lambda a: L.const_vals[a])
        try:
            with torch.no_grad():
                v = n.target(*args, **kwargs)
        except Exception:
            continue
        if isinstance(v, torch.Tensor) and v.is_floating_point() or isinstance(v, torch.Tensor) and v.dtype in (torch.int64, torch.int32, torch.bool):
            L.const_vals[n] = v


def _render_embedded(name: str, t: torch.Tensor) -> str:
    vals = t.reshape(-1).tolist()
    body = [f"def _const_{name}() -> Tensor:",
            f"    var t = Tensor(shp({', '.join(str(d) for d in t.shape)}))"]
    for i, v in enumerate(vals):
        body.append(f"    t.set({i}, {flit(v)})")
    body.append("    return t^")
    return "\n".join(body)


def export(
    model: torch.nn.Module,
    example_inputs: Sequence[torch.Tensor],
    out_dir: str | Path,
    name: str = "model",
    dynamic_shapes=None,
    embed_max_numel: int = 0,
    strict: bool = False,
    emit_shared_lib: bool = False,
    target_cpu: str | None = None,
) -> ExportResult:
    """Export `model` to a self-contained Mojo project in `out_dir`.

    Args:
        model: an ``nn.Module`` (put in eval mode).
        example_inputs: example tensors; shapes are specialised on them unless
            ``dynamic_shapes`` (the torch.export argument) marks a dim dynamic.
        out_dir: output directory (created).
        name: name of the CLI binary built from ``main.mojo``.
        embed_max_numel: weights with at most this many elements are compiled
            into ``model.mojo`` as constants instead of read from weights.bin.
        emit_shared_lib: when True, also emit ``c_api.mojo`` for compiling an
            in-process zero-copy C-ABI shared library (``res.build(shared_lib=True)``
            / ``res.load()``).
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    example_inputs = tuple(example_inputs)
    ep = capture(model, example_inputs, dynamic_shapes, strict)
    gm = ep.graph_module
    graph = gm.graph
    graph.eliminate_dead_code()
    sig = ep.graph_signature

    L = Lowerer()
    state = dict(ep.state_dict)
    consts = dict(ep.constants)
    user_inputs: list[Node] = []
    placeholders = [n for n in graph.nodes if n.op == "placeholder"]
    for spec, node in zip(sig.input_specs, placeholders):
        if spec.kind == InputKind.USER_INPUT:
            user_inputs.append(node)
        elif spec.kind in (InputKind.PARAMETER, InputKind.BUFFER, InputKind.CONSTANT_TENSOR):
            t = state.get(spec.target) if spec.target in state else consts.get(spec.target)
            if t is None:
                raise UnsupportedOp(f"missing value for {spec.target}")
            L.const_vals[node] = t.detach()
            L.weight_names[node] = spec.target
        else:
            raise UnsupportedOp(f"input kind {spec.kind}")

    _fold_constants(ep, L, user_inputs)

    # inputs
    in_args = []
    input_specs = []
    for i, node in enumerate(user_inputs):
        argname = f"x{i}"
        L.env[node] = argname
        val = node.meta["val"]
        dims = []
        for d, s in enumerate(val.shape):
            if isinstance(s, int):
                dims.append(int(s))
            else:
                expr = s.node.expr
                if expr not in L.sym_exprs:
                    L.sym_exprs[expr] = f"{argname}.dim({d})"
                dims.append(None)
        in_args.append(argname)
        input_specs.append({"name": node.name, "shape": dims, "dtype": str(val.dtype).replace("torch.", "")})

    # liveness: index of the last node using each graph value
    order = {n: i for i, n in enumerate(graph.nodes)}
    out_node = next(n for n in graph.nodes if n.op == "output")
    node_last_use: dict[Node, int] = {}
    for n in graph.nodes:
        for i in n.all_input_nodes:
            node_last_use[i] = max(node_last_use.get(i, -1), order[n])

    # constants used by runtime ops become weights (lazily: only if referenced)
    used_ops: dict[str, int] = {}
    body_start = len(L.lines)
    for n in graph.nodes:
        if n.op in ("placeholder", "output"):
            continue
        L.cur_index = order[n]
        if n in L.const_vals:
            continue  # materialised lazily by _materialise below
        if n.op != "call_function":
            raise UnsupportedOp(f"unsupported node kind {n.op}")
        if n.target in SKIP_OPS:
            continue
        if n.target is operator.getitem:
            src = L.env[n.args[0]]
            v = src[n.args[1]]
            if v is None:
                raise UnsupportedOp(f"output {n.args[1]} of {n.args[0].target} is not supported")
            L.env[n] = v
            continue
        h = HANDLERS.get(n.target)
        if h is None:
            raise UnsupportedOp(f"no Mojo lowering for {n.target} (node {n.name})")
        # last use of each input's Mojo variable (for move-reshape)
        _update_last_use(L, n, node_last_use)
        L.env[n] = h(L, n)
        key = str(getattr(n.target, "__name__", n.target))
        used_ops[key] = used_ops.get(key, 0) + 1

    # outputs
    outs = out_node.args[0]
    if not isinstance(outs, (list, tuple)):
        outs = [outs]
    for o in outs:
        if isinstance(o, Node) and o in L.const_vals and o not in L.env:
            _materialise(L, o)
    ret_lines = ["var outs = List[Tensor]()"]
    seen = set()
    output_specs = []
    for o in outs:
        if not isinstance(o, Node):
            raise UnsupportedOp("non-tensor model output")
        v = L.env[o]
        if v in L.local_vars and v not in seen:
            ret_lines.append(f"outs.append({v}^)")
        else:
            ret_lines.append(f"outs.append({v}.copy())")
        seen.add(v)
        output_specs.append({"shape": [int(d) if isinstance(d, int) else None for d in o.meta["val"].shape]})
    ret_lines.append("return outs^")
    body = L.lines[body_start:] + ret_lines

    # --- weights
    embed = [w for w in L.weights if 0 < embed_max_numel and w.tensor.numel() <= embed_max_numel]
    for w in embed:
        w.embed = True
    file_weights = [w for w in L.weights if not w.embed]
    nbytes = write_tensors(out_dir / "weights.bin", [(w.source, w.tensor.numpy()) for w in file_weights])

    # --- ops library
    libinfo = oplib.write_project_lib(out_dir, L.used)
    families, blocks = oplib.load_library()
    syms = oplib.symbols_of(oplib.closure(L.used, blocks), blocks)

    # --- model.mojo
    m = ["# Generated by mojo-torch. Do not edit by hand; re-run the exporter.",
         f"# Source model: {type(model).__name__}",
         "from std.memory import unsafe_memcpy" if emit_shared_lib else "",
         "from tensor import Tensor, FPtr, shp" if emit_shared_lib else "from tensor import Tensor, shp",
         "from tensor_io import TensorFile"]
    m = [ln for ln in m if ln != ""]
    for fam, ss in syms.items():
        m.append(f"from ops.{fam} import {', '.join(ss)}")
    m.append("")
    for w in embed:
        m.append(_render_embedded(w.name, w.tensor))
        m.append("")
    m.append("")
    m.append("struct Model(Movable):")
    if not L.weights:
        m.append("    var _dummy: Int")
    for w in L.weights:
        m.append(f"    var {w.name}: Tensor  # {w.source} {list(w.tensor.shape)}")
    m.append("")
    m.append("    def __init__(out self, weights_path: String) raises:")
    if file_weights:
        m.append("        var f = TensorFile(weights_path)")
    if not L.weights:
        m.append("        self._dummy = 0")
    for w in L.weights:
        if w.embed:
            m.append(f"        self.{w.name} = _const_{w.name}()")
        else:
            m.append(f"        self.{w.name} = f.expect(shp({', '.join(str(d) for d in w.tensor.shape)}))")
    if emit_shared_lib and L.weights:
        m.append("")
        m.append("    def __init__(")
        m.append("        out self,")
        m.append("        *,")
        m.append("        ptrs: Pointer[Int64, MutUntrackedOrigin],")
        m.append("        numels: Pointer[Int64, MutUntrackedOrigin],")
        m.append("    ) raises:")
        for idx_w, w in enumerate(L.weights):
            sh_lit = ", ".join(str(d) for d in w.tensor.shape)
            m.append(f"        self.{w.name} = Tensor(shp({sh_lit}))")
            m.append(f"        if Int(numels[unsafe_offset={idx_w}]) != self.{w.name}.numel:")
            m.append(f'            raise Error("weight {idx_w} numel mismatch")')
            m.append(f"        if self.{w.name}.numel > 0:")
            m.append(f"            var p_{idx_w} = Int(ptrs[unsafe_offset={idx_w}])")
            m.append(f"            if p_{idx_w} == 0:")
            m.append(f'                raise Error("weight {idx_w} null pointer")')
            m.append(f"            unsafe_memcpy(dest=self.{w.name}.data, src=FPtr(unsafe_from_address=p_{idx_w}), count=self.{w.name}.numel)")
    if emit_shared_lib:
        m.append("")
        m.append("    def __init__(out self, *, clone_from: Model):")
        if not L.weights:
            m.append("        self._dummy = 0")
        for w in L.weights:
            m.append(f"        self.{w.name} = clone_from.{w.name}.copy()")
    m.append("")
    m.append(f"    def forward(self, {', '.join(a + ': Tensor' for a in in_args)}) -> List[Tensor]:")
    for ln in body:
        m.append("        " + ln)
    (out_dir / "model.mojo").write_text("\n".join(m) + "\n")

    # --- main.mojo
    (out_dir / "main.mojo").write_text(_main_mojo(input_specs))

    # --- c_api.mojo (optional shared library C-ABI)
    if emit_shared_lib:
        (out_dir / "c_api.mojo").write_text(_c_api_mojo(input_specs, output_specs, L.weights))

    n_params = int(sum(w.tensor.numel() for w in L.weights))
    manifest = {
        "name": name,
        "model": type(model).__name__,
        "inputs": input_specs,
        "outputs": output_specs,
        "aten_ops": dict(sorted(used_ops.items())),
        "op_blocks": libinfo["blocks"],
        "op_families": libinfo["families"],
        "op_source_lines": libinfo["op_source_lines"],
        "parameters": n_params,
        "weights_file_bytes": nbytes,
        "weights": [{"field": w.name, "source": w.source, "shape": list(w.tensor.shape),
                     "embedded": w.embed} for w in L.weights],
        "emit_shared_lib": bool(emit_shared_lib),
        "target_cpu": target_cpu,
        "torch_version": torch.__version__,
    }
    from .weights import write_inputs

    write_inputs(out_dir / "example_inputs.bin",
                 [x.detach().cpu().to(torch.float32).numpy() for x in example_inputs])
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    (out_dir / "README.md").write_text(_readme(name, manifest))
    return ExportResult(out_dir, name, manifest)


def _materialise(L: Lowerer, n: Node) -> None:
    t = L.const_vals[n]
    if t.dtype == torch.bool:
        t = t.to(torch.float32)
    L.env[n] = L.weight(t.to(torch.float32), L.weight_names.get(n, f"const:{n.name}"))


def _update_last_use(L: Lowerer, n: Node, node_last_use: dict[Node, int]) -> None:
    for i in n.all_input_nodes:
        v = L.env.get(i)
        names = v if isinstance(v, list) else [v]
        for nm in names:
            if isinstance(nm, str):
                L.last_use[nm] = max(L.last_use.get(nm, -1), node_last_use.get(i, -1))
    # aliases (identity ops) share a variable: a later use of any alias
    # keeps the variable alive, so take the max over all nodes mapping to it.
    for node, v in L.env.items():
        if isinstance(v, str) and v in L.last_use:
            L.last_use[v] = max(L.last_use[v], node_last_use.get(node, -1))


def _main_mojo(input_specs: list[dict]) -> str:
    reads = []
    for i, s in enumerate(input_specs):
        if all(d is not None for d in s["shape"]):
            reads.append(f"    var x{i} = inf.expect(shp({', '.join(str(d) for d in s['shape'])}))")
        else:
            reads.append(f"    var x{i} = inf.next()")
    args = ", ".join(f"x{i}" for i in range(len(input_specs)))
    return f'''# Generated by mojo-torch: CLI / demo for the exported model.
#
#   ./model weights.bin input.bin output.bin [--bench N]
#
# input.bin / output.bin use the same MTW1 tensor format as weights.bin.
from std.sys import argv
from std.time import perf_counter_ns
from tensor import Tensor, shp
from tensor_io import TensorFile, write_tensors
from model import Model


def main() raises:
    var args = argv()
    if len(args) < 4:
        print("usage: model weights.bin input.bin output.bin [--bench N]")
        return
    var model = Model(String(args[1]))
    var inf = TensorFile(String(args[2]))
{chr(10).join(reads)}
    var outs = model.forward({args})
    write_tensors(String(args[3]), outs)
    if len(args) >= 6 and String(args[4]) == "--bench":
        var iters = Int(String(args[5]))
        var times = List[Float64]()
        for _ in range(iters):
            var t0 = perf_counter_ns()
            var o = model.forward({args})
            var t1 = perf_counter_ns()
            times.append(Float64(t1 - t0) / 1e6)
            _ = len(o)
        sort(times)
        var total: Float64 = 0
        for t in times:
            total += t
        print("bench_ms mean", total / Float64(iters), "median", times[iters // 2], "min", times[0])
'''


def _c_api_mojo(input_specs: list[dict], output_specs: list[dict], weights: list) -> str:
    n_in = len(input_specs)
    n_out = len(output_specs)
    n_w = len(weights)

    # Validation and copy snippets for weight getters/setters.
    w_check_lines = []
    w_set_lines = []
    w_get_lines = []
    w_create_check_lines = []
    for i, w in enumerate(weights):
        numel = int(w.tensor.numel())
        w_create_check_lines.append(f"        if Int(numels[unsafe_offset={i}]) != {numel}:")
        w_create_check_lines.append("            return -3")
        if numel > 0:
            w_create_check_lines.append(f"        if Int(ptrs[unsafe_offset={i}]) == 0:")
            w_create_check_lines.append("            return -1")

        w_check_lines.append(f"        if Int(numels[unsafe_offset={i}]) != mptr[].{w.name}.numel:")
        w_check_lines.append("            return -3")
        w_check_lines.append(f"        if mptr[].{w.name}.numel > 0 and Int(ptrs[unsafe_offset={i}]) == 0:")
        w_check_lines.append("            return -1")

        w_set_lines.append(f"        if mptr[].{w.name}.numel > 0:")
        w_set_lines.append(
            f"            unsafe_memcpy(dest=mptr[].{w.name}.data, "
            f"src=FPtr(unsafe_from_address=Int(ptrs[unsafe_offset={i}])), "
            f"count=mptr[].{w.name}.numel)"
        )
        w_get_lines.append(f"        if mptr[].{w.name}.numel > 0:")
        w_get_lines.append(
            f"            unsafe_memcpy(dest=FPtr(unsafe_from_address=Int(ptrs[unsafe_offset={i}])), "
            f"src=mptr[].{w.name}.data, "
            f"count=mptr[].{w.name}.numel)"
        )

    # Input reconstruction via zero-copy Tensor.view_external + ASAP drop guards.
    in_build_lines = []
    in_drop_lines = []
    if n_in > 0:
        in_build_lines.append("        if in_ptrs_addr == 0 or in_ranks_addr == 0:")
        in_build_lines.append("            return -1")
        in_build_lines.append("        var in_ptrs = I64Ptr(unsafe_from_address=in_ptrs_addr)")
        in_build_lines.append("        var in_ranks = I64Ptr(unsafe_from_address=in_ranks_addr)")
        in_build_lines.append("        var shape_off = 0")
        for i in range(n_in):
            in_build_lines.append(f"        var rk_{i} = Int(in_ranks[unsafe_offset={i}])")
            in_build_lines.append(f"        if rk_{i} < 0:")
            in_build_lines.append("            return -1")
            in_build_lines.append(f"        var sh_{i} = List[Int]()")
            in_build_lines.append(f"        if rk_{i} > 0:")
            in_build_lines.append("            if in_shapes_addr == 0:")
            in_build_lines.append("                return -1")
            in_build_lines.append("            var in_shapes = I64Ptr(unsafe_from_address=in_shapes_addr)")
            in_build_lines.append(f"            for d in range(rk_{i}):")
            in_build_lines.append("                sh_" + str(i) + ".append(Int(in_shapes[unsafe_offset=shape_off + d]))")
            in_build_lines.append(f"            shape_off += rk_{i}")
            in_build_lines.append(f"        var addr_{i} = Int(in_ptrs[unsafe_offset={i}])")
            in_build_lines.append(f"        var x{i} = Tensor.view_external(addr_{i}, sh_{i})")
            in_build_lines.append(f"        if x{i}.numel > 0 and addr_{i} == 0:")
            in_build_lines.append(f"            _ = x{i}^")
            in_build_lines.append("            return -1")
            in_drop_lines.append(f"        _ = x{i}^")

    fwd_args = ", ".join(f"x{i}" for i in range(n_in))

    create_from_ptrs_body = (
        f'''        var ptrs = I64Ptr(unsafe_from_address=weight_ptrs_addr)
        var numels = I64Ptr(unsafe_from_address=weight_numels_addr)
{chr(10).join(w_create_check_lines)}
        var model = Model(ptrs=ptrs, numels=numels)'''
        if n_w > 0
        else '''        var model = Model("")'''
    )

    set_weights_body = (
        f'''    if weight_ptrs_addr == 0 or weight_numels_addr == 0:
        return -1
    var mptr = ModelPtr(unsafe_from_address=handle)
    var ptrs = I64Ptr(unsafe_from_address=weight_ptrs_addr)
    var numels = I64Ptr(unsafe_from_address=weight_numels_addr)
{chr(10).join(ln[4:] for ln in w_check_lines)}
{chr(10).join(ln[4:] for ln in w_set_lines)}
    return 0'''
        if n_w > 0
        else "    return 0"
    )

    get_weights_body = (
        f'''    if weight_ptrs_addr == 0 or weight_numels_addr == 0:
        return -1
    var mptr = ModelPtr(unsafe_from_address=handle)
    var ptrs = I64Ptr(unsafe_from_address=weight_ptrs_addr)
    var numels = I64Ptr(unsafe_from_address=weight_numels_addr)
{chr(10).join(ln[4:] for ln in w_check_lines)}
{chr(10).join(ln[4:] for ln in w_get_lines)}
    return 0'''
        if n_w > 0
        else "    return 0"
    )

    w_ptr_null_guard = (
        "    if weight_ptrs_addr == 0 or weight_numels_addr == 0:\n        return -1\n"
        if n_w > 0
        else ""
    )

    return f'''# Generated by mojo-torch: in-process zero-copy C-ABI shared-library bindings.
#
# Compile with:
#   mojo build -O3 --num-threads=1 --emit shared-lib -I . c_api.mojo -o lib<name>.so
#
# Error codes:
#    0 : success
#   -1 : invalid argument / null pointer / count mismatch
#   -2 : runtime exception caught inside Mojo
#   -3 : weight numel mismatch
#   -4 : output buffer capacity too small (out_ranks / out_shapes populated)
from std.memory import unsafe_memcpy
from std.memory.alloc import unsafe_alloc
from tensor import Tensor, FPtr
from model import Model

comptime U8Ptr = Pointer[UInt8, MutUntrackedOrigin]
comptime I64Ptr = Pointer[Int64, MutUntrackedOrigin]
comptime ModelPtr = Pointer[Model, MutUntrackedOrigin]
comptime MT_MAX_RANK = 8
comptime MT_N_INPUTS = {n_in}
comptime MT_N_OUTPUTS = {n_out}
comptime MT_N_WEIGHTS = {n_w}


@export("mt_abi_version")
def mt_abi_version() abi("C") -> Int32:
    return 1


@export("mt_create")
def mt_create(
    weights_path_addr: Int, weights_path_len: Int, handle_out_addr: Int
) abi("C") -> Int32:
    if (
        handle_out_addr == 0
        or weights_path_len < 0
        or (weights_path_len > 0 and weights_path_addr == 0)
    ):
        return -1
    try:
        var path = String("")
        if weights_path_len > 0:
            var bs = List[UInt8](length=weights_path_len, fill=0)
            unsafe_memcpy(
                dest=bs.unsafe_ptr(),
                src=U8Ptr(unsafe_from_address=weights_path_addr),
                count=weights_path_len,
            )
            path = String(unsafe_from_utf8=Span(bs))
            _ = bs^
        var model = Model(path)
        var ptr = unsafe_alloc[Model](1)
        ptr.unsafe_write(model^)
        var hout = I64Ptr(unsafe_from_address=handle_out_addr)
        hout[unsafe_offset=0] = Int64(Int(ptr))
        return 0
    except:
        return -2


@export("mt_create_from_ptrs")
def mt_create_from_ptrs(
    weight_ptrs_addr: Int,
    weight_numels_addr: Int,
    n_weights: Int,
    handle_out_addr: Int,
) abi("C") -> Int32:
    if handle_out_addr == 0 or n_weights != MT_N_WEIGHTS:
        return -1
{w_ptr_null_guard}    try:
{create_from_ptrs_body}
        var ptr = unsafe_alloc[Model](1)
        ptr.unsafe_write(model^)
        var hout = I64Ptr(unsafe_from_address=handle_out_addr)
        hout[unsafe_offset=0] = Int64(Int(ptr))
        return 0
    except:
        return -2


@export("mt_destroy")
def mt_destroy(handle: Int) abi("C") -> Int32:
    if handle == 0:
        return 0
    var ptr = ModelPtr(unsafe_from_address=handle)
    _ = ptr.unsafe_take_pointee()
    ptr.unsafe_free()
    return 0


@export("mt_clone")
def mt_clone(handle: Int, handle_out_addr: Int) abi("C") -> Int32:
    if handle == 0 or handle_out_addr == 0:
        return -1
    var src = ModelPtr(unsafe_from_address=handle)
    var cloned = Model(clone_from=src[])
    var ptr = unsafe_alloc[Model](1)
    ptr.unsafe_write(cloned^)
    var hout = I64Ptr(unsafe_from_address=handle_out_addr)
    hout[unsafe_offset=0] = Int64(Int(ptr))
    return 0


@export("mt_set_weights")
def mt_set_weights(
    handle: Int,
    weight_ptrs_addr: Int,
    weight_numels_addr: Int,
    n_weights: Int,
) abi("C") -> Int32:
    if handle == 0 or n_weights != MT_N_WEIGHTS:
        return -1
{set_weights_body}


@export("mt_get_weights")
def mt_get_weights(
    handle: Int,
    weight_ptrs_addr: Int,
    weight_numels_addr: Int,
    n_weights: Int,
) abi("C") -> Int32:
    if handle == 0 or n_weights != MT_N_WEIGHTS:
        return -1
{get_weights_body}


@export("mt_forward")
def mt_forward(
    handle: Int,
    in_ptrs_addr: Int,
    in_ranks_addr: Int,
    in_shapes_addr: Int,
    n_inputs: Int,
    out_ptrs_addr: Int,
    out_capacities_addr: Int,
    out_ranks_addr: Int,
    out_shapes_addr: Int,
    n_outputs: Int,
) abi("C") -> Int32:
    if handle == 0 or n_inputs != MT_N_INPUTS or n_outputs != MT_N_OUTPUTS:
        return -1
    var mptr = ModelPtr(unsafe_from_address=handle)
{chr(10).join(ln[4:] for ln in in_build_lines)}
    var outs = mptr[].forward({fwd_args})
{chr(10).join(ln[4:] for ln in in_drop_lines)}
    if len(outs) != MT_N_OUTPUTS:
        _ = outs^
        return -2
    if out_ranks_addr != 0:
        var oranks = I64Ptr(unsafe_from_address=out_ranks_addr)
        for k in range(MT_N_OUTPUTS):
            oranks[unsafe_offset=k] = Int64(outs[k].rank())
    if out_shapes_addr != 0:
        var oshapes = I64Ptr(unsafe_from_address=out_shapes_addr)
        for k in range(MT_N_OUTPUTS):
            var rk = min(outs[k].rank(), MT_MAX_RANK)
            for d in range(rk):
                oshapes[unsafe_offset=k * MT_MAX_RANK + d] = Int64(outs[k].shape[d])
    comptime if MT_N_OUTPUTS > 0:
        if out_ptrs_addr == 0 or out_capacities_addr == 0:
            _ = outs^
            return -1
        var optrs = I64Ptr(unsafe_from_address=out_ptrs_addr)
        var ocaps = I64Ptr(unsafe_from_address=out_capacities_addr)
        for k in range(MT_N_OUTPUTS):
            if Int(ocaps[unsafe_offset=k]) < outs[k].numel:
                _ = outs^
                return -4
        for k in range(MT_N_OUTPUTS):
            if outs[k].numel > 0:
                var dst_addr = Int(optrs[unsafe_offset=k])
                if dst_addr == 0:
                    _ = outs^
                    return -1
                unsafe_memcpy(
                    dest=FPtr(unsafe_from_address=dst_addr),
                    src=outs[k].data,
                    count=outs[k].numel,
                )
    _ = outs^
    return 0
'''


def _readme(name: str, man: dict) -> str:
    ops = "\n".join(f"| `{k}` | {v} |" for k, v in man["aten_ops"].items())
    fams = "\n".join(f"- `ops/{f}.mojo`: {', '.join(b)}" for f, b in man["op_families"].items())
    return f"""# {name} (generated by mojo-torch)

Model `{man['model']}` exported to Mojo. {man['parameters']:,} parameters,
{man['op_source_lines']} lines of operator code.

## Build and run

```sh
mojo build -O3 -I . main.mojo -o {name}
./{name} weights.bin input.bin output.bin [--bench 100]
```

`input.bin` / `output.bin` / `weights.bin` use the MTW1 format (see
`tensor_io.mojo`): magic `MTW1`, u32 version, u32 count, then per tensor
u32 name length + name, u32 rank, u32 dims, raw little-endian float32 data.

Inputs: {json.dumps(man['inputs'])}

## aten ops in the graph

| op | count |
|---|---|
{ops}

## Operator files copied

{fams}
"""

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

    def build(self, **kw) -> Path:
        from .runtime import build

        return build(self.out_dir, self.name, **kw)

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
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    example_inputs = tuple(example_inputs)
    ep = capture(model, example_inputs, dynamic_shapes, strict)
    gm = ep.graph_module
    graph = gm.graph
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
         "from tensor import Tensor, shp",
         "from tensor_io import TensorFile"]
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
    m.append("        var f = TensorFile(weights_path)")
    if not L.weights:
        m.append("        self._dummy = 0")
    for w in L.weights:
        if w.embed:
            m.append(f"        self.{w.name} = _const_{w.name}()")
        else:
            m.append(f"        self.{w.name} = f.expect(shp({', '.join(str(d) for d in w.tensor.shape)}))")
    m.append("")
    m.append(f"    def forward(self, {', '.join(a + ': Tensor' for a in in_args)}) -> List[Tensor]:")
    for ln in body:
        m.append("        " + ln)
    (out_dir / "model.mojo").write_text("\n".join(m) + "\n")

    # --- main.mojo
    (out_dir / "main.mojo").write_text(_main_mojo(input_specs))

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

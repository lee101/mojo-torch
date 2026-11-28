# mojo-torch

Export small PyTorch models to **tiny, self-contained Mojo projects** for
on-device inference. No runtime, no framework: the output is a directory with a
generated `model.mojo`, the handful of operator implementations the graph
actually uses, a flat weights file and a CLI.

```python
import torch, mojo_torch

model = MyNet().eval()
res = mojo_torch.export(model, (torch.randn(1, 40, 100),), "out/mynet", name="mynet")
res.build()                      # mojo build -O3 main.mojo -o out/mynet/mynet
y = res.run(torch.randn(1, 40, 100))[0]   # numpy, checked against PyTorch in the tests
print(res.bench(torch.randn(1, 40, 100)))  # {'mean_ms': ..., 'median_ms': ..., 'min_ms': ...}
```

Tested with Mojo 1.2.0 and PyTorch 2.15 on Apple Silicon (M4).

## What gets generated

```
out/mynet/
  model.mojo        # struct Model: one Tensor field per weight, __init__(weights_path), forward(...)
  main.mojo         # CLI: ./mynet weights.bin input.bin output.bin [--bench N]
  ops/              # ONLY the operator blocks this graph needs, one op family per file
    linear.mojo     #   e.g. gemm + linear
    activation.mojo #   e.g. relu (and nothing else from the activation family)
  tensor.mojo       # the Tensor struct (heap float32 buffer + shape + contiguous strides)
  tensor_io.mojo    # MTW1 reader/writer
  tuning.mojo       # GEMM micro-tile parameters (rewritten by the autotuner)
  weights.bin       # MTW1 weights
  example_inputs.bin
  manifest.json     # inputs/outputs, aten ops, op blocks used, parameter count, weight list
  README.md
```

For the 3-layer test MLP the whole `ops/` directory is ~460 lines (GEMM,
linear and the activation kernels it uses); a GRU model gets the GRU block
and nothing from conv, norm, attention, pooling, ... A test asserts that a
`Linear-ReLU-Linear` net gets exactly `activation.mojo` (with `relu` but no
other activation) and `linear.mojo`.

Generated `forward` for that MLP:

```mojo
    def forward(self, x0: Tensor) -> List[Tensor]:
        var v1 = linear(x0, self.w0, self.w1)
        var v2 = relu(v1)
        var v3 = linear(v2, self.w2, self.w3)
        var outs = List[Tensor]()
        outs.append(v3^)
        return outs^
```

## Design

**Capture.** `torch.export.export(model.eval(), example_inputs, dynamic_shapes=...)`
followed by `run_decompositions({})`: this functionalises the graph (no in-place
ops, no aliasing) but keeps high-level aten ops such as `aten.linear`,
`aten.conv1d`, `aten.layer_norm`, `aten.scaled_dot_product_attention`, so each
maps to one tuned kernel instead of a soup of primitives.

**RNNs.** `aten.gru.input` / `aten.lstm.input` are composite ops whose fake
kernel unrolls over time, so `torch.export` would bake in the sequence length.
Before export, mojo-torch swaps every `nn.GRU` / `nn.LSTM` (in a deep copy of
the model) for a drop-in module that calls a custom op
`mojo_torch::rnn_layer` once per layer and direction. The op has an opaque fake
kernel, so a dynamic time axis survives export, and it lowers 1:1 onto the Mojo
`gru_layer` / `lstm_layer`. Multi-layer, bidirectional, batch-first or
seq-first and unbatched inputs are supported (LSTM `proj_size` is not).

**Constant folding.** Every node whose inputs are all parameters/buffers/
constants is evaluated in PyTorch at export time and stored as a weight.
Weights that a kernel wants in a different layout are re-laid-out at export
time (linear and RNN weights are stored pre-transposed as `[in, out]` so the
GEMM streams contiguous rows).

**Lowering.** Each supported aten op has a Python handler
(`mojo_torch/lowering.py`) that emits Mojo statements and records which
library blocks it needs. Values are `Tensor` variables; Python scalars and int
lists become literals; symbolic sizes (dynamic shapes) become `x0.dim(i)`
expressions. A liveness pass lets view-like ops on dead temporaries reuse the
buffer (`v5^.reshaped(...)`, a move, no copy); identity ops (`clone`,
`dropout`, `contiguous`, `detach`, ...) alias the input variable; Mojo's ASAP
destruction frees each intermediate right after its last use.

**Tensor.** `struct Tensor(Movable)`: a 64-byte aligned heap `float32` buffer,
`shape` and contiguous row-major `strides`. Every op returns a fresh
contiguous tensor; permute/slice/expand materialise. Integer inputs (e.g. token
ids for `embedding`) are carried as float32 (exact below 2^24).

**Operator library** (`mojo_torch/mojo_lib/ops/*.mojo`). Each family file is
a header plus blocks introduced by `# @op <name> deps=<a>,<b>`. The pruner takes
the dependency closure of the requested blocks and writes each family file
with only those blocks, plus generated cross-family imports.

**Kernels.**
* GEMM (`gemm` block): `C[M,N] = A[M,K] @ B[K,N] (+ row/col bias)`. A
  register-tiled micro-kernel keeps `MM_MR x MM_NV` SIMD accumulators
  (`SIMD[float32, simd_width_of[float32]()]`, compile-time unrolled with
  `comptime for`), broadcasts `MM_MR` scalars of A and streams `MM_NV` vectors
  of a B row per `k`, with fma. Edge tiles fall back to 1-vector and scalar
  paths. `linear`, `mm`, `addmm`, `bmm`, `matmul`, conv, RNN input/recurrent
  projections and attention all go through it.
* conv1d / conv2d: im2col into a scratch buffer + GEMM (weights `[Cout,
  Cin*K]` as A, columns as B, per-row bias), any stride/padding/dilation and
  groups (depthwise included).
* GRU / LSTM: one GEMM for the input projection of all timesteps, then per
  step a `[B,H] x [H,G*H]` GEMM and SIMD gate math (`vectorize`-style loops
  over the hidden size).
* Elementwise binary ops broadcast NumPy-style: trailing dims that are
  contiguous (or broadcast) in both operands are collapsed into one inner run
  that is processed with `vectorize`; same-shape and scalar operands have fast
  paths. Unary activations/maths use `vectorize` over the flat buffer.
* layer_norm / batch_norm / softmax / reductions use SIMD row loops.

Single-threaded: `parallelize` is not available in the Mojo 1.2 std wheel.

**Autotuning.** `python -m mojo_torch.autotune out/mynet` rewrites
`tuning.mojo` with each `(MM_MR, MM_NV)` candidate, builds the project with
`mojo build -O3`, times the real model on `example_inputs.bin` with the
generated CLI's `--bench`, then keeps the fastest variant and writes
`autotune.json`.

**Weights format (MTW1).** All integers little-endian `uint32`:
`"MTW1"`, version `1`, tensor count, then per tensor: name length, UTF-8
name, rank, dims, raw little-endian `float32` data (row-major). The same format
is used for CLI inputs/outputs. Small weights can be compiled into
`model.mojo` instead: `export(..., embed_max_numel=N)`.

## Supported ops

| family (`ops/*.mojo`) | aten ops |
|---|---|
| linear | `linear`, `mm`, `addmm`, `bmm`, `matmul` (2-D rhs, batched with broadcast, vector rhs/lhs) |
| conv | `conv1d`, `conv2d`, `convolution` (not transposed); stride, padding (incl. `'same'`/`'valid'`), dilation, groups |
| rnn | `nn.GRU`, `nn.LSTM` via `mojo_torch::rnn_layer` (also `aten.gru.input` / `aten.lstm.input` with static shapes) |
| attention | `scaled_dot_product_attention` (optional `is_causal`, custom `scale`; no `attn_mask`) |
| activation | `relu`, `gelu` (erf and tanh), `silu`, `mish`, `tanh`, `sigmoid`, `elu`, `leaky_relu`, `softplus`, `hardtanh`, `relu6`, `hardsigmoid`, `hardswish`, `clamp`, `clamp_min`, `clamp_max` |
| softmax | `softmax`, `log_softmax`, `_softmax`, `_log_softmax` |
| norm | `layer_norm`, `native_layer_norm`, `batch_norm` / `_native_batch_norm_legit_no_training` (inference), `group_norm`, `rms_norm` |
| elementwise | `add`, `sub`, `rsub`, `mul`, `div` (tensor/scalar, broadcasting, `alpha`), `maximum`, `minimum`, `pow`, `neg`, `exp`, `log`, `sqrt`, `rsqrt`, `abs`, `reciprocal`, `square` |
| reduce | `mean`, `sum`, `amax`, `amin`, `max.dim` (values) over any set of dims, `keepdim` |
| shape | `view`, `reshape`, `flatten`, `unflatten`, `squeeze`, `unsqueeze`, `permute`, `transpose`, `t`, `expand`, `select`, `slice`, `narrow`, `cat`, `stack`, `split`, `split_with_sizes`, `chunk`, `unbind`, `constant_pad_nd`, `pad` (constant) |
| embedding | `embedding` |
| pool | `max_pool1d/2d`, `avg_pool1d/2d`, `adaptive_avg_pool1d/2d` |
| (codegen only) | `clone`, `contiguous`, `dropout`, `detach`, `alias`, `_to_copy`, `zeros/ones/full(_like)`, `sym_size`, SymInt arithmetic |

Anything else raises `mojo_torch.UnsupportedOp` naming the op.

## Adding an op

1. Write the kernel in the right family file under `mojo_torch/mojo_lib/ops/`
   (or a new file), after a marker line:
   ```mojo
   # @op my_op deps=gemm
   def my_op(x: Tensor, alpha: Float32) -> Tensor:
       var y = Tensor(x.shape)
       ...
       return y^
   ```
   List other blocks it calls in `deps=`; cross-family imports are generated.
   If a local `Tensor` is only used through its raw `.data` pointer in its last
   statement, end its lifetime explicitly after the call (`_ = tmp^`): Mojo's
   ASAP destruction would otherwise free it before the pointer is used.
2. Register a handler in `mojo_torch/lowering.py`:
   ```python
   @op(aten.my_op.default)
   def _my_op(L, n):
       L.use("my_op")
       return L.assign(f"my_op({L.tensor(n.args[0])}, {flit(n.args[1])})")
   ```
3. Add a module using it to `tests/models.py` / `tests/test_models.py`.

## Tests

```sh
uv venv --python 3.12 && uv pip install -e ".[test]" pytest-xdist
pytest -n 6        # export + mojo build + run + allclose(atol=rtol=1e-4) per model
```

`tests/test_models.py` exports and checks: an MLP (GELU/tanh/sigmoid/SiLU),
a keyword-spotting style conv1d net (BatchNorm, dilated + grouped + strided +
depthwise conv, max-pool, hardswish, ELU, mean, log_softmax), a conv2d net
(BatchNorm2d, relu6, max/avg/adaptive pooling, softmax), a GRU net (2-layer +
bidirectional, returns `h_n`), a seq-first 2-layer LSTM (returns `c_n`), a
transformer block (LayerNorm, `nn.MultiheadAttention`, tanh-GELU MLP, causal
SDPA, chunk/view/transpose), an "ops zoo" (embedding, broadcasting, scalar
ops, cat/stack/split/pad/expand/slice with steps, amax/sum/mean, group_norm,
rms_norm, softplus, max.dim), plus a dynamic time axis (one build run at
T=7/20/133), embedded weights, the pruning guarantee, the weights format and
the unsupported-op error.

## Results

Measured on an Apple M4 (macOS, Mojo 1.2.0, PyTorch 2.15, `benchmarks/bench.py
--iters 300`). Mojo time is `Model.forward` inside the generated binary
(single thread); PyTorch is eager `model(*inputs)` under
`torch.inference_mode()`. Inputs are batch-1 style: MLP `[1, 64]`, conv1d
`[1, 40, 100]` (KWS-like), conv2d `[1, 3, 16, 16]`, GRU `[1, 100, 40]`
(2-layer GRU + bidirectional GRU), LSTM `[50, 1, 20]` (2 layers),
attention `[1, 32, 64]` (MHA block + causal SDPA head).

Both runtimes were measured back to back. The machine is shared (other
workloads were running), so treat the absolute numbers as indicative: an
earlier run under much heavier load gave 2-3x slower absolute times with
the same ranking.

| model | params | op code (lines) | Mojo median (min) | PyTorch 1 thread | PyTorch 4 threads | speed-up vs best PyTorch median | max abs err |
|---|---|---|---|---|---|---|---|
| mlp | 26,122 | 461 | 0.005 (0.004) ms | 0.018 (0.017) ms | 0.016 (0.015) ms | 3.2x | 7.5e-08 |
| conv1d_kws | 36,236 | 931 | 0.118 (0.103) ms | 0.214 (0.208) ms | 1.117 (0.851) ms | 1.8x | 0.0e+00 |
| conv2d | 8,010 | 728 | 0.031 (0.027) ms | 0.061 (0.052) ms | 0.124 (0.113) ms | 2.0x | 1.5e-08 |
| gru | 72,400 | 415 | 0.249 (0.239) ms | 1.743 (1.654) ms | 1.724 (1.649) ms | 6.9x | 1.2e-07 |
| lstm | 32,452 | 406 | 0.069 (0.064) ms | 0.482 (0.465) ms | 0.477 (0.466) ms | 6.9x | 6.0e-08 |
| attention | 62,464 | 645 | 0.105 (0.102) ms | 0.101 (0.091) ms | 0.163 (0.122) ms | 1.0x | 4.8e-07 |

"op code" is the number of lines in the generated `ops/` directory (the
operator library plus runtime is ~1,900 lines of Mojo; each model gets only the blocks it uses).
Parity: every test model matches PyTorch within `atol = rtol = 1e-4` in
`pytest`; the observed max abs error is 1e-7 to 5e-7 (float32 rounding).

Where the wins come from: for these sizes PyTorch eager is dominated by
per-op dispatch overhead (RNNs especially: one dispatch per gate op per step),
while the generated code is straight-line calls into SIMD kernels with the
whole model compiled together. The attention block is the exception (on par):
it is GEMM- and softmax-bound at `T = 32` and PyTorch's kernels there are
already good, while mojo-torch materialises every transpose/reshape.

### Autotuning

`python -m mojo_torch.autotune bench_out/<model> --iters 300` (each candidate is
a full `mojo build -O3` + benchmark of the real model; stage 1 sweeps the
multi-row tile with `MV_NV=8`, stage 2 sweeps the single-row tile). These
sweeps ran during the heavier-load period, hence the higher absolute times:

| model | default (MR=4, NV=2, MV=8) median | best found | best median |
|---|---|---|---|
| gru | 0.659 ms | MR=2, NV=4, MV=8 | 0.612 ms |
| conv1d_kws | 0.245 ms | MR=4, NV=4, MV=8 | 0.226 ms |

The multi-row tile choice moves results by 5-10%, which is close to the noise
level on the shared machine. The single-row (mat-vec) tile matters more: on
the batch-1 GRU model, `MV_NV=2` (two FMA chains, i.e. the old behaviour)
gives 0.884 ms vs 0.612 ms with `MV_NV=8`. That observation is why single-row
GEMMs got their own tile parameter. The tuner writes the winner to
`tuning.mojo` (kept on re-export) and the full sweep to `autotune.json`.



## Used by

[audio2face-mojo](https://github.com/lee101/audio2face-mojo): a 0.28M-parameter
audio-to-ARKit-blendshape network (conv1d + GRU) exported with a dynamic time
axis plus a 40 ms streaming step; Mojo output matches PyTorch to 9e-7 and the
autotuned net runs ~1000x faster than real time on one M4 core.

## Limitations

* float32 only, CPU only, single-threaded.
* Static shapes by default; dynamic dims via `torch.export.Dim` work for ops
  whose shapes are computed at runtime (conv, linear, RNN, elementwise,
  reshape with symbolic sizes). Data-dependent control flow is not supported
  (it is not exportable anyway).
* No transposed convolution, no attention masks, no quantisation, no LSTM
  projections, no in-place/mutable state (buffers are read-only weights).
* Every op allocates its output; there is no memory planner yet. For the
  small models this targets, allocation is a small fraction of runtime, but a
  static arena would remove it.
* The GEMM has no K-blocking for cache, which is fine for the layer sizes of
  on-device audio/vision nets (a few hundred channels) but not for large
  matrices.
* Each op is a separate function call; there is no operator fusion (e.g.
  conv+bn+relu) beyond what export-time constant folding gives.

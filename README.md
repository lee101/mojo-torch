# mojo-torch

Export small PyTorch models to **tiny, self-contained Mojo projects** for
on-device inference, zero-copy in-process C-ABI execution, and AOT-compiled
native CPU training & online test-time training (TTT). No Python runtime or
framework dependency in the generated Mojo code: the output is a directory
with a generated `model.mojo`, only the operator kernels the graph uses, a
flat weights file, a standalone CLI, and an optional C-ABI shared library.

```python
import torch, mojo_torch

model = MyNet().eval()

# 1. Standalone CLI binary
res = mojo_torch.export(model, (torch.randn(1, 40, 100),), "out/mynet", name="mynet")
res.build()                                 # mojo build -O3 --num-threads=1 main.mojo -o out/mynet/mynet
y = res.run(torch.randn(1, 40, 100))[0]     # numpy, checked against PyTorch in tests
print(res.bench(torch.randn(1, 40, 100)))   # {'mean_ms': ..., 'median_ms': ..., 'min_ms': ...}
```

Tested with Mojo 1.2.0 and PyTorch 2.15 on Apple Silicon (M4, macOS) and Intel Broadwell AVX2 (`x86-64-v3`, Linux).

## What's new in v0.2.0

* **In-process zero-copy C-ABI shared libraries** (`emit_shared_lib=True`, `res.load()` -> `SharedLibModel`):
  compiles `c_api.mojo` via `mojo build -O3 --num-threads=1 --emit shared-lib`
  (with optional portable `target_cpu="x86-64-v3"`), wraps caller NumPy/PyTorch
  buffers via non-owning `Tensor.view_external`, and supports live `get_weights` /
  `set_weights` and `m.bench(...)` with zero subprocess or file I/O overhead.
* **AOT-compiled native Mojo training & online TTT** (`export_trainable(...)`,
  `res.load_trainable()` -> `TrainableMojoModel`): lowers the FX graph to
  reverse-mode autograd in generated Mojo (`forward_infer`, `forward_train` with
  a minimal `ForwardCache`, `backward`), 6 fused single-pass losses, exact
  PyTorch `AdamW` / `SGD` (+ Nesterov) with global L2 gradient clipping,
  custom Python loss gradients (`backward_custom`), and zero-Python-roundtrip
  multi-epoch proximal online TTT (`snapshot_base`, `ttt_adapt`, `reset_base`).
* **AVX2 6×16 zero-spill GEMM + K-blocking + NN/NT/TN**: inverted-broadcast
  `6x2` (`MM_MR=6, MM_NV=2`, 15/16 YMM registers) micro-kernel, cache blocking
  (`KC=256, MC=96, NC=256`), transpose-free `gemm_nn` / `gemm_nt` / `gemm_tn`,
  and optional multi-worker dispatch (`max.algorithm.parallelize`) for large
  GEMMs (`>= 16M` FLOPs).
* **Extended op coverage**: general 1- and 2-operand `einsum`, SDPA additive
  and boolean `attn_mask` (including all-masked rows without NaNs), `where`,
  `masked_fill`, comparisons, logical ops, `var`/`std`, `sin`/`cos`, `argmax`,
  `repeat`, `one_hot`, and vectorized non-affine `layer_norm`/`rms_norm`.

## In-Process C-ABI Inference (`SharedLibModel`)

```python
import torch, mojo_torch

model = MyNet().eval()
x = torch.randn(64, 48)
res = mojo_torch.export(model, (x,), "out/mynet", name="mynet", emit_shared_lib=True)
res.build(shared_lib=True, target_cpu="x86-64-v3")  # portable AVX2/FMA shared library

with res.load() as m:
    y = m(x)[0]                 # zero-copy NumPy input view -> NumPy output
    m.set_weights(new_state)    # hot-swap weights from a PyTorch state_dict or list
    stats = m.bench(x, iters=200)
```

Exported C-ABI symbols (`c_api.mojo`): `mt_abi_version`, `mt_create`,
`mt_create_from_ptrs`, `mt_destroy`, `mt_set_weights`, `mt_get_weights`,
`mt_forward`. Dynamic shapes work transparently across calls (buffers resize
automatically when an output shape grows).

## AOT Native Training & Online TTT (`TrainableMojoModel`)

```python
import torch, mojo_torch

model = MyModel()
B = torch.export.Dim("B", min=1, max=4096)
res = mojo_torch.export_trainable(
    model, (x_batch, r_batch), "out/train_mynet", name="train_mynet",
    dynamic_shapes=({0: B}, {0: B}),
)
res.build(shared_lib=True, main="c_api_train.mojo", target_cpu="x86-64-v3")

with res.load_trainable() as m:
    # 1. Single-call native training step (zero_grad -> forward_train -> loss -> backward -> clip -> AdamW)
    loss = m.train_step(
        (x_batch, r_batch), y_batch,
        loss="smooth_l1", loss_beta=0.5,
        optimizer="adamw", lr=1e-3, wd=1e-2, clip_norm=1.0,
    )

    # 2. Online test-time training (TTT) with proximal anchor 0.5 * ttt_prox * ||w - w_base||^2
    m.snapshot_base()
    ttt_loss = m.ttt_adapt(
        (x_recent, r_recent), y_recent,
        epochs=2, batch_size=64, loss="smooth_l1", loss_beta=0.5,
        lr=1e-3, wd=1e-2, clip_norm=1.0, ttt_prox=0.02,
    )
    preds = m.forward(x_live, r_live)[0]
    m.reset_base()              # exact 0.0 restoration to the base snapshot

    # 3. Custom Python loss gradient (e.g. portfolio Sharpe or custom objective)
    m.zero_grad()
    out = m.forward_train(x_batch, r_batch)[0]
    d_out = compute_custom_loss_grad(out)
    m.backward_custom(d_out)
    m.optim_step(optimizer="adamw", lr=1e-3, wd=1e-2, clip_norm=1.0)
```

Additional C-ABI symbols in `c_api_train.mojo`: `mt_has_training`,
`mt_forward_train`, `mt_backward_custom`, `mt_get_grads`, `mt_zero_grad`,
`mt_reset_optim`, `mt_snapshot_base`, `mt_reset_base`, `mt_optim_step`,
`mt_train_step`, and `mt_ttt_adapt` (executes the entire multi-epoch mini-batch
loop inside compiled Mojo with zero Python round-trips).

### Fused losses, optimizers & backward VJPs

* **6 fused single-pass losses** (`mojo_lib/train/losses.mojo`, optional mask broadcasting):
  * `mse` (0): mean squared error
  * `smooth_l1` / `huber` (1): exact PyTorch `F.smooth_l1_loss(beta=loss_beta)`
  * `l1` / `mae` (2): mean absolute error
  * `bce_with_logits` / `bce` (3): numerically stable binary cross-entropy with logits
  * `cross_entropy` / `ce` (4): log-softmax + NLL over the last dimension
  * `cs_mae_ic` / `cs_l1_ic` (5): cross-sectional masked L1 + `beta * (1 - Pearson IC)`
* **Optimizers & regularizers** (`mojo_lib/train/optim.mojo`):
  * Exact PyTorch `adamw` (`beta1`, `beta2`, `eps`, decoupled `wd`), `sgd` and
    `sgd_nesterov` (`momentum`, `wd`)
  * Global L2 gradient norm clipping (`clip_norm`, float64 norm accumulation)
  * Online TTT proximal anchor (`ttt_prox`): adds `ttt_prox * (w - base)` to
    gradients before clipping and `0.5 * ttt_prox * sum((w - base)^2)` to loss
* **Supported backward VJPs** (`mojo_lib/train/ops_bwd.mojo`):
  `linear` (native PyTorch `[out, in]` layout, transpose-free via `gemm_nn`/`gemm_tn`),
  `mm`, `addmm`, `bmm`, `matmul`, `einsum`, `conv1d` (stride/padding/dilation/groups),
  `layer_norm`, `rms_norm`, `softmax`, `log_softmax`, `scaled_dot_product_attention`
  (additive/bool masks & causal), activations (`relu`, `gelu` erf & tanh, `silu`,
  `mish`, `tanh`, `sigmoid`, `elu`, `leaky_relu`, `softplus`, `hardsigmoid`,
  `hardswish`, `clamp`/`hardtanh`/`relu6`), binary ops (`add`, `sub`, `rsub`, `mul`,
  `div`, `pow`, `maximum`, `minimum` with broadcast reduction), scalar & unary math
  (`neg`, `exp`, `log`, `sqrt`, `rsqrt`, `abs`, `reciprocal`, `square`, `sin`, `cos`),
  `where`, `masked_fill`, reductions (`sum`, `mean`, `var`, `std`), shape/indexing
  (`view`/`reshape`/`flatten`/`squeeze`/`unsqueeze`, `permute`/`transpose`, `slice`,
  `select`, `narrow`, `cat`, `stack`, `split`/`chunk`, `expand`, `repeat`, `pad`,
  `embedding`).

## What gets generated

```
out/mynet/
  model.mojo        # Model (inference) or TrainableModel + ForwardCache (trainable)
  main.mojo         # CLI: ./mynet weights.bin input.bin output.bin [--bench N]
  c_api.mojo        # (when emit_shared_lib=True) zero-copy C-ABI inference bindings
  c_api_train.mojo  # (when export_trainable) C-ABI training & Online TTT bindings
  ops/              # ONLY the forward operator blocks this graph needs
  train/            # (when export_trainable) ops_bwd.mojo, losses.mojo, optim.mojo
  tensor.mojo       # 64-byte aligned float32 Tensor (owning + non-owning view_external)
  tensor_io.mojo    # MTW1 reader/writer
  tuning.mojo       # GEMM micro-tile parameters (rewritten by the autotuner)
  weights.bin       # MTW1 weights
  example_inputs.bin
  manifest.json     # inputs/outputs, aten ops, op blocks, parameter count, weight list
```

For the 3-layer test MLP the whole `ops/` directory is ~1,100 lines (GEMM,
linear, and `relu` only); a GRU model gets the GRU block and nothing from conv,
norm, attention, pooling, etc. A test asserts that a `Linear-ReLU-Linear` net
gets only `activation.mojo` (with `relu` and no other activation) and
`linear.mojo`.

## Design

**Capture.** `torch.export.export(model.eval(), example_inputs, dynamic_shapes=...)`
followed by `run_decompositions({})`: this functionalises the graph (no in-place
ops, no aliasing) while keeping high-level aten ops (`aten.linear`, `aten.conv1d`,
`aten.layer_norm`, `aten.scaled_dot_product_attention`, `aten.einsum`), so each
maps to a tuned kernel instead of decomposed primitives.

**RNNs.** Before export, mojo-torch swaps every `nn.GRU` / `nn.LSTM` (in a deep
copy) for a drop-in module calling a custom op `mojo_torch::rnn_layer` with an
opaque fake kernel so a dynamic time axis survives export and lowers 1:1 to
`gru_layer` / `lstm_layer`.

**Constant folding.** Inference export folds parameter/buffer subgraphs and
pre-transposes linear/RNN weights to `[in, out]`. Trainable export folds only
non-parameter constants/buffers and keeps trainable parameters in native PyTorch
layout (`[out, in]`) so `set_weights` / `get_weights` / `get_grads` match
PyTorch `state_dict()` shapes 1:1 with zero transposition.

**Operator library & kernels.** Each family under `mojo_torch/mojo_lib/ops/`
uses `# @op <name> deps=<a>,<b>` markers so only the transitive dependency
closure is copied into each exported project.
* GEMM (`linear.mojo`): `MM_MR=6, MM_NV=2` register-tiled micro-kernel (15/16
  AVX2 YMM registers, zero spills), `MV_NV=8` mat-vec path, L1/L2 K-blocking
  (`KC=256, MC=96, NC=256`), transpose-free `gemm_nn` / `gemm_nt` / `gemm_tn`,
  and optional multi-worker dispatch (`max.algorithm.parallelize`) above 16M FLOPs.
* `conv1d` / `conv2d`: im2col + GEMM with arbitrary stride, padding, dilation,
  and groups.
* `GRU` / `LSTM`: fused input projection GEMM + per-step recurrent GEMM and
  SIMD gate math.
* Elementwise, norm, softmax, reductions, losses, and optimizers use Mojo SIMD
  `vectorize` loops.

**Autotuning.** `python -m mojo_torch.autotune out/mynet` sweeps `(MM_MR, MM_NV)`
and `MV_NV` in `tuning.mojo`, rebuilds with `mojo build -O3`, benchmarks on
`example_inputs.bin`, and keeps the fastest configuration.

**Weights format (MTW1).** Little-endian `uint32` header (`"MTW1"`, version `1`,
tensor count), followed per tensor by name length, UTF-8 name, rank, dims, and
raw little-endian `float32` row-major data. Small inference weights can be
embedded directly into `model.mojo` with `embed_max_numel=N`.

## Supported forward ops

| family (`ops/*.mojo`) | aten ops |
|---|---|
| linear | `linear`, `mm`, `addmm`, `bmm`, `matmul`, `einsum` (1- and 2-operand contractions, batch broadcast, transposes, reductions) |
| conv | `conv1d`, `conv2d`, `convolution` (not transposed); stride, padding (`'same'`/`'valid'`), dilation, groups |
| rnn | `nn.GRU`, `nn.LSTM` via `mojo_torch::rnn_layer` (also `aten.gru.input` / `aten.lstm.input` with static shapes) |
| attention | `scaled_dot_product_attention` (additive and boolean `attn_mask`, all-masked row safe, `is_causal`, custom `scale`) |
| activation | `relu`, `gelu` (erf and tanh), `silu`, `mish`, `tanh`, `sigmoid`, `elu`, `leaky_relu`, `softplus`, `hardtanh`, `relu6`, `hardsigmoid`, `hardswish`, `clamp`, `clamp_min`, `clamp_max` |
| softmax | `softmax`, `log_softmax`, `_softmax`, `_log_softmax` |
| norm | `layer_norm`, `native_layer_norm`, `batch_norm` / `_native_batch_norm_legit_no_training` (inference), `group_norm`, `rms_norm` |
| elementwise | `add`, `sub`, `rsub`, `mul`, `div`, `maximum`, `minimum`, `pow`, `neg`, `exp`, `log`, `sqrt`, `rsqrt`, `abs`, `reciprocal`, `square`, `sin`, `cos`, comparisons (`lt`/`le`/`gt`/`ge`/`eq`/`ne`), `logical_not`/`bitwise_not`, `logical_and`/`bitwise_and`, `logical_or`/`bitwise_or`, `where`, `masked_fill` |
| reduce | `mean`, `sum`, `var`, `std`, `amax`, `amin`, `argmax`, `max.dim` (values) over any set of dims, `keepdim` |
| shape | `view`, `reshape`, `flatten`, `unflatten`, `squeeze`, `unsqueeze`, `permute`, `transpose`, `t`, `expand`, `repeat`, `select`, `slice`, `narrow`, `cat`, `stack`, `split`, `split_with_sizes`, `chunk`, `unbind`, `one_hot`, `constant_pad_nd`, `pad` (constant) |
| embedding | `embedding` |
| pool | `max_pool1d/2d`, `avg_pool1d/2d`, `adaptive_avg_pool1d/2d` |
| (codegen only) | `clone`, `contiguous`, `dropout`, `detach`, `alias`, `_to_copy`, `zeros/ones/full(_like)`, `scalar_tensor`, `sym_size`, SymInt arithmetic |

Anything else raises `mojo_torch.UnsupportedOp` naming the op.

## Tests

```sh
pip install -e ".[test]"
CUDA_VISIBLE_DEVICES="" pytest -q tests/
```

The test suite covers:
* `tests/test_models.py`: CLI export + numerical parity for MLP, conv1d, conv2d,
  GRU, LSTM, transformer attention, ops zoo, dynamic time axis, embedded weights,
  operator pruning, MTW1 round-trip, and `UnsupportedOp`.
* `tests/test_shared_lib_and_trading_ops.py`: `gemm_nn`/`gemm_nt`/`gemm_tn`
  (single- and multi-worker), `Tensor.view_external`, masked SDPA (including
  all-masked rows), trading ops zoo, 8 einsum patterns, `SharedLibModel`
  lifecycle/hot-swap weights, dynamic shapes, and standalone builds.
* `tests/test_training_and_ttt.py`: gradient parity across all 6 fused losses,
  `Conv1dNet`, `MaskedMHABlock`, `TradingMoSE`, `BackwardOpsZoo`, 10-step exact
  `AdamW` and `SGD` (plain & Nesterov) trajectory parity, proximal Online TTT
  + exact `0.0` `reset_base`, custom `backward_custom` (Sharpe loss), sliced
  3D parameter weights + `x86-64-v3` zero-AVX-512 verification, and speed benchmarks.

## Results

### v0.2.0 — Linux Broadwell AVX2 (`x86-64-v3`, C-ABI Inference, AOT Training & Online TTT)

Measured with `benchmarks/bench_train_and_ffi.py --iters 200 --train-steps 200 --ttt-reps 15 --target-cpu x86-64-v3`
(saved in `benchmarks/results_v020.json`) on Intel Xeon E5-2697 v4 (Broadwell,
AVX2/FMA, Linux 6.8, Python 3.12.3, Mojo 1.2.0, PyTorch 2.15.0, CPU only).
Generated `.so` libraries were compiled with `--target-cpu x86-64-v3` and
verified by `objdump -d` to contain **0 AVX-512 instructions**. Both Mojo and
PyTorch 1T are single-threaded; PyTorch 36T is PyTorch's default thread count
on this host (which incurs thread-pool overhead on small batch workloads).

#### (a) In-Process C-ABI Inference (`SharedLibModel`)

| model | input | params | Mojo C-ABI median (min) | PyTorch 1T | PyTorch 36T | speedup vs PT 1T | speedup vs PT 36T | max abs err |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `mlp_b1` | `[1,64]` | 26,122 | 0.0110 (0.0108) ms | 0.1070 ms | 0.1747 ms | **9.7x** | **15.8x** | 6.71e-08 |
| `conv1d_kws` | `[1,40,100]` | 36,236 | 0.2942 (0.2368) ms | 0.8044 ms | 1.1641 ms | **2.7x** | **4.0x** | 2.38e-07 |
| `gru_b1` | `[1,100,40]` | 72,400 | 0.6125 (0.5170) ms | 8.4787 ms | 13.5910 ms | **13.8x** | **22.2x** | 1.94e-07 |
| `mose4_b64` | `[64,71]+[64,11]` | 16,016 | 0.0878 (0.0857) ms | 0.3829 ms | 0.4999 ms | **4.4x** | **5.7x** | 4.77e-07 |
| `cross_asset_block` | `[2,32,64]` | 45,384 | 0.3540 (0.3449) ms | 0.7279 ms | 0.8572 ms | **2.1x** | **2.4x** | 4.77e-07 |

#### (b) AOT Native Training (`TrainableMojoModel`, 200 AdamW steps + global L2 grad clip)

| model | input | params | loss | Mojo 200-step (per step) | PyTorch 1T | PyTorch 36T | speedup vs PT 1T | speedup vs PT 36T | max weight err (200 steps) |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|
| `mose4_b64` | `[64,71]+[64,11]` | 16,016 | `smooth_l1` | 105.59 ms (0.528 ms) | 592.18 ms | 997.68 ms | **5.6x** | **9.4x** | 3.65e-07 |
| `residual_mlp_b64` | `[64,48]` | 12,104 | `smooth_l1` | 56.72 ms (0.284 ms) | 556.58 ms | 747.13 ms | **9.8x** | **13.2x** | 3.05e-07 |
| `conv1d_net_b8` | `[8,8,25]` | 1,262 | `smooth_l1` | 53.38 ms (0.267 ms) | 590.57 ms | 2446.38 ms | **11.1x** | **45.8x** | 4.25e-07 |
| `masked_mha_b2` | `[2,16,32]` | 10,440 | `mse` | 59.49 ms (0.297 ms) | 635.91 ms | 1262.29 ms | **10.7x** | **21.2x** | 6.29e-04* |

\*In `masked_mha_b2`, extreme `-1e9` attention mask entries produce near-zero gradients on `bias_proj` where AdamW's `1 / (sqrt(v) + 1e-8)` amplifies float32 rounding over 200 steps; single-step gradient parity is `< 1e-5` (verified in `tests/test_training_and_ttt.py`).

#### (c) Zero-Python-Roundtrip Online TTT (`mt_ttt_adapt`, `mose4_ttt`, N=256, batch_size=64, `ttt_prox=0.02`)

| epochs | Mojo `ttt_adapt` median | PyTorch 1T median | PyTorch 36T median | speedup vs PT 1T | speedup vs PT 36T | max weight err | max pred err |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 2 | 3.315 ms | 31.048 ms | 42.358 ms | **9.4x** | **12.8x** | 1.53e-06 | 4.17e-07 |
| 3 | 4.310 ms | 46.154 ms | 76.714 ms | **10.7x** | **17.8x** | 1.22e-06 | 4.17e-07 |
| 5 | 7.276 ms | 78.085 ms | 120.472 ms | **10.7x** | **16.6x** | 6.78e-07 | 4.77e-07 |

### v0.1.0 — Apple M4 (macOS, standalone CLI inference)

Measured on an Apple M4 (macOS, Mojo 1.2.0, PyTorch 2.15, `benchmarks/bench.py --iters 300`, single-threaded Mojo CLI vs PyTorch eager under `torch.inference_mode()`):

| model | params | op code (lines) | Mojo median (min) | PyTorch 1 thread | PyTorch 4 threads | speed-up vs best PyTorch median | max abs err |
|---|---:|---:|---:|---:|---:|---:|---:|
| mlp | 26,122 | 461 | 0.005 (0.004) ms | 0.018 (0.017) ms | 0.016 (0.015) ms | 3.2x | 7.5e-08 |
| conv1d_kws | 36,236 | 931 | 0.118 (0.103) ms | 0.214 (0.208) ms | 1.117 (0.851) ms | 1.8x | 0.0e+00 |
| conv2d | 8,010 | 728 | 0.031 (0.027) ms | 0.061 (0.052) ms | 0.124 (0.113) ms | 2.0x | 1.5e-08 |
| gru | 72,400 | 415 | 0.249 (0.239) ms | 1.743 (1.654) ms | 1.724 (1.649) ms | 6.9x | 1.2e-07 |
| lstm | 32,452 | 406 | 0.069 (0.064) ms | 0.482 (0.465) ms | 0.477 (0.466) ms | 6.9x | 6.0e-08 |
| attention | 62,464 | 645 | 0.105 (0.102) ms | 0.101 (0.091) ms | 0.163 (0.122) ms | 1.0x | 4.8e-07 |

## Used by

[audio2face-mojo](https://github.com/lee101/audio2face-mojo): a 0.28M-parameter
audio-to-ARKit-blendshape network (conv1d + GRU) exported with a dynamic time
axis plus a 40 ms streaming step; Mojo output matches PyTorch to 9e-7 and the
autotuned net runs ~1000x faster than real time on one M4 core.

## Limitations

* float32 only, CPU only.
* Static shapes by default; dynamic dims via `torch.export.Dim` work for ops
  whose shapes are computed at runtime (conv, linear, RNN, elementwise,
  reshape with symbolic sizes). Data-dependent control flow is not supported
  (it is not exportable anyway).
* No transposed convolution, no quantisation, no LSTM projections.
* Trainable export (`export_trainable`) currently targets feed-forward,
  conv1d, attention, and MoE/MLP architectures (not conv2d, RNN, or training-mode
  BatchNorm backward yet).
* Every op allocates its output; there is no static memory arena yet.
* Each op is a separate function call (beyond fused loss+grad and export-time
  constant folding).

"""Shape-polymorphic RNN layers for export.

``aten.gru.input`` / ``aten.lstm.input`` are composite ops whose fake
implementation unrolls over time, so ``torch.export`` specialises the sequence
length. Before exporting, mojo-torch swaps every ``nn.GRU`` / ``nn.LSTM`` (in
a deep copy of the model) for :class:`ExportRNN`, which calls the custom op
``mojo_torch::rnn_layer`` once per layer and direction. The op has an opaque
fake kernel, so a dynamic time axis survives export, and the lowering maps it
1:1 onto ``gru_layer`` / ``lstm_layer`` in the Mojo library.
"""
from __future__ import annotations

import copy

import torch
import torch.nn as nn
from torch import Tensor

GRU, LSTM = 0, 1


@torch.library.custom_op("mojo_torch::rnn_layer", mutates_args=())
def rnn_layer(x: Tensor, h0: Tensor, c0: Tensor, w_ih: Tensor, w_hh: Tensor, b_ih: Tensor,
              b_hh: Tensor, kind: int, reverse: bool, has_bias: bool) -> tuple[Tensor, Tensor, Tensor]:
    """One layer, one direction. x [B, T, I], h0/c0 [B, H] -> out [B, T, H], hn, cn."""
    xs = torch.flip(x, [1]) if reverse else x
    params = [w_ih, w_hh, b_ih, b_hh] if has_bias else [w_ih, w_hh]
    if kind == GRU:
        out, hn = torch._VF.gru(xs, h0.unsqueeze(0), params, has_bias, 1, 0.0, False, False, True)
        cn = torch.zeros_like(hn)
    else:
        out, hn, cn = torch._VF.lstm(xs, (h0.unsqueeze(0), c0.unsqueeze(0)), params, has_bias, 1, 0.0,
                                     False, False, True)
    if reverse:
        out = torch.flip(out, [1])
    return out.contiguous(), hn[0].contiguous(), cn[0].contiguous()


@rnn_layer.register_fake
def _(x, h0, c0, w_ih, w_hh, b_ih, b_hh, kind, reverse, has_bias):
    B, T = x.shape[0], x.shape[1]
    H = w_hh.shape[1]
    return x.new_empty(B, T, H), h0.new_empty(B, H), h0.new_empty(B, H)


class ExportRNN(nn.Module):
    """Drop-in replacement for nn.GRU / nn.LSTM (same parameters, same outputs)."""

    def __init__(self, rnn: nn.RNNBase):
        super().__init__()
        if getattr(rnn, "proj_size", 0):
            raise NotImplementedError("LSTM proj_size is not supported")
        self.kind = GRU if isinstance(rnn, nn.GRU) else LSTM
        self.hidden_size = rnn.hidden_size
        self.num_layers = rnn.num_layers
        self.bidirectional = rnn.bidirectional
        self.batch_first = rnn.batch_first
        self.bias = rnn.bias
        for name in rnn._flat_weights_names:
            setattr(self, name, getattr(rnn, name))  # same Parameter objects / names

    def forward(self, x, hx=None):
        batched = x.dim() == 3
        if not batched:
            x = x.unsqueeze(0)
        elif not self.batch_first:
            x = x.transpose(0, 1)
        B = x.shape[0]
        ndir = 2 if self.bidirectional else 1
        H = self.hidden_size
        if self.kind == GRU:
            h0 = hx
            c0 = None
        else:
            h0, c0 = hx if hx is not None else (None, None)
        if h0 is None:
            h0 = x.new_zeros(self.num_layers * ndir, B, H)
        elif not batched:
            h0 = h0.unsqueeze(1)
        if c0 is None:  # GRU: c0 is an unused placeholder, reuse h0
            c0 = h0 if self.kind == GRU else x.new_zeros(self.num_layers * ndir, B, H)
        elif not batched:
            c0 = c0.unsqueeze(1)
        hns, cns = [], []
        inp = x
        for layer in range(self.num_layers):
            outs = []
            for d in range(ndir):
                sfx = f"_l{layer}" + ("_reverse" if d == 1 else "")
                w_ih = getattr(self, "weight_ih" + sfx)
                w_hh = getattr(self, "weight_hh" + sfx)
                if self.bias:
                    b_ih, b_hh = getattr(self, "bias_ih" + sfx), getattr(self, "bias_hh" + sfx)
                else:
                    b_ih = b_hh = w_ih  # unused
                k = layer * ndir + d
                o, hn, cn = torch.ops.mojo_torch.rnn_layer(inp, h0[k], c0[k], w_ih, w_hh, b_ih, b_hh,
                                                           self.kind, d == 1, self.bias)
                outs.append(o)
                hns.append(hn)
                cns.append(cn)
            inp = outs[0] if ndir == 1 else torch.cat(outs, dim=2)
        out = inp
        hn = torch.stack(hns, 0)
        cn = torch.stack(cns, 0)
        if not batched:
            out, hn, cn = out[0], hn[:, 0], cn[:, 0]
        elif not self.batch_first:
            out = out.transpose(0, 1)
        if self.kind == GRU:
            return out, hn
        return out, (hn, cn)


def swap_rnns(model: nn.Module) -> nn.Module:
    """Deep-copy `model` and replace GRU/LSTM submodules with ExportRNN."""
    if not any(isinstance(m, (nn.GRU, nn.LSTM)) for m in model.modules()):
        return model
    model = copy.deepcopy(model)
    if isinstance(model, (nn.GRU, nn.LSTM)):
        return ExportRNN(model)
    for name, mod in list(model.named_modules()):
        for cname, child in list(mod.named_children()):
            if isinstance(child, (nn.GRU, nn.LSTM)):
                setattr(mod, cname, ExportRNN(child))
    return model

"""Export a small conv + GRU model to Mojo, build it, run it and compare.

    python examples/quickstart.py [out_dir]
"""
import sys

import numpy as np
import torch
import torch.nn as nn

import mojo_torch


class TinyAudioNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv1d(40, 64, 5, padding=2)
        self.gru = nn.GRU(64, 64, batch_first=True)
        self.head = nn.Linear(64, 10)

    def forward(self, x):  # x: [B, 40, T]
        y = torch.relu(self.conv(x)).transpose(1, 2)
        y, _ = self.gru(y)
        return self.head(y).log_softmax(-1)


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else "out/tiny_audio"
    torch.manual_seed(0)
    model = TinyAudioNet().eval()
    x = torch.randn(1, 40, 100)
    T = torch.export.Dim("T", min=4, max=10_000)  # optional: dynamic time axis
    res = mojo_torch.export(model, (x,), out, name="tiny_audio", dynamic_shapes=({2: T},))
    print("ops used:", res.manifest["op_blocks"])
    print("parameters:", res.manifest["parameters"], "op source lines:", res.manifest["op_source_lines"])
    res.build()  # mojo build -O3 main.mojo
    for t in (100, 37):
        xi = torch.randn(1, 40, t)
        y = res.run(xi)[0]
        with torch.no_grad():
            ref = model(xi).numpy()
        print(f"T={t}: max abs err vs PyTorch = {np.abs(y - ref).max():.2e}")
    print("latency:", res.bench(x, iters=100))


if __name__ == "__main__":
    main()

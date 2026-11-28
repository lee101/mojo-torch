"""Small models used by the tests and the benchmark."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class MLP(nn.Module):
    def __init__(self, d_in=64, d_h=128, d_out=10):
        super().__init__()
        self.l1 = nn.Linear(d_in, d_h)
        self.l2 = nn.Linear(d_h, d_h)
        self.l3 = nn.Linear(d_h, d_out)

    def forward(self, x):
        x = F.gelu(self.l1(x))
        x = torch.tanh(self.l2(x)) + torch.sigmoid(x) * F.silu(x)
        return self.l3(F.relu(x))


class ConvNet1d(nn.Module):
    """Audio-style 1-D conv stack (keyword-spotting shaped)."""

    def __init__(self, c_in=40, n_cls=12):
        super().__init__()
        self.c1 = nn.Conv1d(c_in, 64, 5, padding=2)
        self.b1 = nn.BatchNorm1d(64)
        self.c2 = nn.Conv1d(64, 64, 3, padding=2, dilation=2, groups=4)
        self.c3 = nn.Conv1d(64, 96, 3, stride=2, padding=1)
        self.dw = nn.Conv1d(96, 96, 3, padding=1, groups=96, bias=False)
        self.fc = nn.Linear(96, n_cls)

    def forward(self, x):
        x = F.relu(self.b1(self.c1(x)))
        x = F.max_pool1d(F.leaky_relu(self.c2(x), 0.1), 2)
        x = F.hardswish(self.c3(x))
        x = F.elu(self.dw(x)) + x
        x = x.mean(dim=-1)
        return F.log_softmax(self.fc(x), dim=-1)


class ConvNet2d(nn.Module):
    def __init__(self):
        super().__init__()
        self.c1 = nn.Conv2d(3, 16, 3, padding=1)
        self.b1 = nn.BatchNorm2d(16)
        self.c2 = nn.Conv2d(16, 32, 3, stride=2, padding=1)
        self.c3 = nn.Conv2d(32, 32, (3, 1), padding=(1, 0), groups=2)
        self.fc = nn.Linear(32 * 2 * 2, 10)

    def forward(self, x):
        x = F.relu6(self.b1(self.c1(x)))
        x = F.max_pool2d(x, 2)
        x = F.relu(self.c2(x))
        x = F.avg_pool2d(self.c3(x), 2) + F.adaptive_avg_pool2d(x, (2, 2))
        return torch.softmax(self.fc(torch.flatten(x, 1)), dim=1)


class GRUNet(nn.Module):
    def __init__(self, d_in=40, h=64, n_out=16):
        super().__init__()
        self.inp = nn.Linear(d_in, h)
        self.gru = nn.GRU(h, h, num_layers=2, batch_first=True)
        self.bigru = nn.GRU(h, 32, batch_first=True, bidirectional=True)
        self.out = nn.Linear(64, n_out)

    def forward(self, x):
        y, _ = self.gru(torch.relu(self.inp(x)))
        y, hn = self.bigru(y)
        return self.out(y), hn


class LSTMNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.lstm = nn.LSTM(20, 48, num_layers=2)  # seq-first
        self.fc = nn.Linear(48, 4)

    def forward(self, x):
        y, (h, c) = self.lstm(x)
        return self.fc(y[-1]), c


class AttnBlock(nn.Module):
    """Pre-norm transformer block with MHA + GELU MLP, then a causal head."""

    def __init__(self, d=64, heads=4):
        super().__init__()
        self.ln1 = nn.LayerNorm(d)
        self.att = nn.MultiheadAttention(d, heads, batch_first=True)
        self.ln2 = nn.LayerNorm(d)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(approximate="tanh"), nn.Linear(4 * d, d))
        self.qkv = nn.Linear(d, 3 * d)
        self.heads = heads

    def forward(self, x):
        h = self.ln1(x)
        a, _ = self.att(h, h, h, need_weights=False)
        x = x + a
        x = x + self.mlp(self.ln2(x))
        B, T, D = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q = q.view(B, T, self.heads, D // self.heads).transpose(1, 2)
        k = k.view(B, T, self.heads, D // self.heads).transpose(1, 2)
        v = v.view(B, T, self.heads, D // self.heads).transpose(1, 2)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return x + y.transpose(1, 2).reshape(B, T, D)


class OpsZoo(nn.Module):
    """Broadcasting, scalar, shape and reduction ops."""

    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(50, 16)
        self.scale = nn.Parameter(torch.randn(16))
        self.gn = nn.GroupNorm(4, 8)
        self.rms = nn.RMSNorm(16)

    def forward(self, x, idx):
        e = self.emb(idx)  # [2, 5, 16]
        y = x * self.scale + 1.5  # [2, 5, 16]
        y = y - e / 2.0
        y = torch.cat([y, e.permute(0, 1, 2)[:, :3]], dim=1)  # [2, 8, 16]
        z = torch.stack([y.amax(dim=1), y.sum(dim=1), y.mean(dim=(1, 2), keepdim=True).squeeze(-1).expand(2, 16)], dim=1)
        a, b = y.split([3, 5], dim=1)
        c = F.pad(a, (1, 2, 0, 1), value=0.25)  # [2, 4, 19]
        r = torch.sqrt(torch.abs(y) + 1) * torch.rsqrt(y * y + 1.0) - torch.exp(-y.abs())
        r = self.gn(r) + self.rms(r)
        w = 2.0 - torch.clamp(b, -0.5, 0.5) ** 2
        return z, c, r.transpose(1, 2).contiguous().view(2, -1), w.max(dim=1).values, F.softplus(y[:, 1::2, ::3])

"""Export each test model, build it with Mojo and compare against PyTorch."""
import numpy as np
import pytest
import torch

import mojo_torch
from models import AttnBlock, ConvNet1d, ConvNet2d, GRUNet, LSTMNet, MLP, OpsZoo

ATOL = 1e-4
RTOL = 1e-4


def _randomise_bn(m):
    for mod in m.modules():
        if isinstance(mod, (torch.nn.BatchNorm1d, torch.nn.BatchNorm2d)):
            mod.running_mean.uniform_(-0.5, 0.5)
            mod.running_var.uniform_(0.5, 2.0)
            mod.weight.data.uniform_(0.5, 1.5)
            mod.bias.data.uniform_(-0.2, 0.2)


CASES = {
    "mlp": (lambda: MLP(), lambda: (torch.randn(8, 64),)),
    "conv1d": (lambda: ConvNet1d(), lambda: (torch.randn(2, 40, 50),)),
    "conv2d": (lambda: ConvNet2d(), lambda: (torch.randn(2, 3, 16, 16),)),
    "gru": (lambda: GRUNet(), lambda: (torch.randn(2, 30, 40),)),
    "lstm": (lambda: LSTMNet(), lambda: (torch.randn(25, 3, 20),)),
    "attention": (lambda: AttnBlock(), lambda: (torch.randn(2, 12, 64),)),
    "ops_zoo": (lambda: OpsZoo(), lambda: (torch.randn(2, 5, 16), torch.randint(0, 50, (2, 5)))),
}


def _check(model, inputs, out_dir, name, **kw):
    model.eval()
    with torch.no_grad():
        ref = model(*inputs)
    if isinstance(ref, torch.Tensor):
        ref = (ref,)
    res = mojo_torch.export(model, inputs, out_dir, name=name, **kw)
    res.build()
    outs = res.run(*inputs)
    assert len(outs) == len(ref)
    errs = []
    for o, r in zip(outs, ref):
        r = r.numpy()
        assert o.shape == r.shape, (o.shape, r.shape)
        np.testing.assert_allclose(o, r, atol=ATOL, rtol=RTOL)
        errs.append(float(np.abs(o - r).max()))
    return res, errs


@pytest.mark.parametrize("case", list(CASES))
def test_model_matches_pytorch(case, tmp_path):
    torch.manual_seed(0)
    make_model, make_inputs = CASES[case]
    model = make_model()
    _randomise_bn(model)
    res, errs = _check(model, make_inputs(), tmp_path / case, case)
    print(case, "max abs err", max(errs), "ops", res.manifest["op_blocks"])


def test_tiny_net_gets_tiny_code(tmp_path):
    """Only used operators are copied into the generated project."""
    torch.manual_seed(0)
    m = torch.nn.Sequential(torch.nn.Linear(4, 8), torch.nn.ReLU(), torch.nn.Linear(8, 2))
    res, _ = _check(m, (torch.randn(1, 4),), tmp_path / "tiny", "tiny")
    files = sorted(p.name for p in (tmp_path / "tiny" / "ops").glob("*.mojo"))
    assert files == ["__init__.mojo", "activation.mojo", "linear.mojo"]
    src = (tmp_path / "tiny" / "ops" / "activation.mojo").read_text()
    assert "def relu" in src and "def leaky_relu" not in src and "def clamp" not in src
    assert "def conv1d" not in "".join(p.read_text() for p in (tmp_path / "tiny" / "ops").glob("*.mojo"))
    assert res.manifest["parameters"] == 4 * 8 + 8 + 8 * 2 + 2


def test_embedded_weights(tmp_path):
    torch.manual_seed(0)
    m = torch.nn.Sequential(torch.nn.Linear(3, 4), torch.nn.Tanh(), torch.nn.Linear(4, 2))
    res, _ = _check(m, (torch.randn(2, 3),), tmp_path / "emb", "emb", embed_max_numel=1000)
    assert all(w["embedded"] for w in res.manifest["weights"])
    assert "_const_w0" in (tmp_path / "emb" / "model.mojo").read_text()


def test_dynamic_time_dim(tmp_path):
    """Export once with a dynamic time axis and run on several lengths."""
    torch.manual_seed(0)

    class Net(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = torch.nn.Conv1d(16, 32, 3, padding=1)
            self.gru = torch.nn.GRU(32, 24, batch_first=True)
            self.fc = torch.nn.Linear(24, 5)

        def forward(self, x):
            y = torch.relu(self.conv(x)).transpose(1, 2)
            y, _ = self.gru(y)
            return torch.sigmoid(self.fc(y))

    m = Net().eval()
    T = torch.export.Dim("T", min=4, max=4096)
    res = mojo_torch.export(m, (torch.randn(1, 16, 20),), tmp_path / "dyn", name="dyn",
                            dynamic_shapes=({2: T},))
    res.build()
    assert res.manifest["inputs"][0]["shape"] == [1, 16, None]
    for t in (7, 20, 133):
        x = torch.randn(1, 16, t)
        with torch.no_grad():
            ref = m(x).numpy()
        out = res.run(x)[0]
        assert out.shape == ref.shape
        np.testing.assert_allclose(out, ref, atol=ATOL, rtol=RTOL)


def test_weights_roundtrip(tmp_path):
    from mojo_torch.weights import read_tensors, write_tensors

    a = np.random.randn(3, 4).astype(np.float32)
    b = np.float32(2.5).reshape(())
    write_tensors(tmp_path / "w.bin", [("a", a), ("b", b)])
    out = read_tensors(tmp_path / "w.bin")
    assert out[0][0] == "a" and np.array_equal(out[0][1], a)
    assert out[1][1].shape == () and out[1][1] == 2.5


def test_unsupported_op_is_reported(tmp_path):
    class Bad(torch.nn.Module):
        def forward(self, x):
            return torch.fft.rfft(x).abs()

    with pytest.raises(mojo_torch.UnsupportedOp):
        mojo_torch.export(Bad(), (torch.randn(8),), tmp_path / "bad")

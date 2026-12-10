# Shape / data-movement ops. All outputs are contiguous.
from std.memory import unsafe_memcpy
from tensor import Tensor, FPtr, norm_dim, shp, contiguous_strides, infer_shape

# @op reshape
def reshape(x: Tensor, shape: List[Int]) -> Tensor:
    """Copying reshape (the exporter uses `x^.reshaped(...)` when x is dead)."""
    var y = Tensor(infer_shape(shape, x.numel))
    unsafe_memcpy(dest=y.data, src=x.data, count=x.numel)
    return y^


def clone(x: Tensor) -> Tensor:
    return x.copy()


# @op permute
def permute(x: Tensor, perm: List[Int]) -> Tensor:
    var r = x.rank()
    var oshape = List[Int]()
    var ist = List[Int]()  # input stride for each output dim
    for i in range(r):
        var p = norm_dim(perm[i], r)
        oshape.append(x.shape[p])
        ist.append(x.strides[p])
    var y = Tensor(oshape)
    if r == 0:
        y.set(0, x.get(0))
        return y^
    var inner = oshape[r - 1]
    var istr = ist[r - 1]
    var outer = y.numel // max(inner, 1)
    var idx = List[Int](length=r, fill=0)
    var src = 0
    for o in range(outer):
        var yp = y.data.unsafe_offset(o * inner)
        var xp = x.data.unsafe_offset(src)
        if istr == 1:
            unsafe_memcpy(dest=yp, src=xp, count=inner)
        else:
            for j in range(inner):
                yp[unsafe_offset=j] = xp[unsafe_offset=j * istr]
        var k = r - 2
        while k >= 0:
            idx[k] += 1
            src += ist[k]
            if idx[k] < oshape[k]:
                break
            src -= ist[k] * oshape[k]
            idx[k] = 0
            k -= 1
    return y^


def transpose(x: Tensor, d0: Int, d1: Int) -> Tensor:
    var r = x.rank()
    var perm = List[Int]()
    for i in range(r):
        perm.append(i)
    var a = norm_dim(d0, r)
    var b = norm_dim(d1, r)
    perm[a] = b
    perm[b] = a
    return permute(x, perm)


# @op slice
def slice_dim(x: Tensor, dim: Int, start_in: Int, end_in: Int, step: Int) -> Tensor:
    """x[..., start:end:step, ...] along `dim` (Python slice semantics)."""
    var d = norm_dim(dim, x.rank())
    var n = x.shape[d]
    var start = start_in
    var end = end_in
    if start < 0:
        start += n
    if end < 0:
        end += n
    start = min(max(start, 0), n)
    end = min(max(end, start), n)
    var cnt = max(0, (end - start + step - 1) // step)
    var oshape = x.shape.copy()
    oshape[d] = cnt
    var inner = 1
    for i in range(d + 1, x.rank()):
        inner *= x.shape[i]
    var outer = x.numel // max(n * inner, 1)
    var y = Tensor(oshape)
    for o in range(outer):
        for k in range(cnt):
            unsafe_memcpy(
                dest=y.data.unsafe_offset((o * cnt + k) * inner),
                src=x.data.unsafe_offset((o * n + start + k * step) * inner),
                count=inner,
            )
    return y^


def select(x: Tensor, dim: Int, index: Int) -> Tensor:
    var d = norm_dim(dim, x.rank())
    var i = index if index >= 0 else index + x.shape[d]
    var y = slice_dim(x, d, i, i + 1, 1)
    var oshape = List[Int]()
    for k in range(x.rank()):
        if k != d:
            oshape.append(x.shape[k])
    return y^.reshaped(oshape)


# @op cat
def cat_into(mut y: Tensor, x: Tensor, dim: Int, offset: Int):
    """Copy x into y at `offset` along `dim` (torch.cat = several calls)."""
    var d = norm_dim(dim, y.rank())
    var inner = 1
    for i in range(d + 1, y.rank()):
        inner *= y.shape[i]
    var ny = y.shape[d]
    var nx = x.shape[d]
    var outer = x.numel // max(nx * inner, 1)
    for o in range(outer):
        unsafe_memcpy(
            dest=y.data.unsafe_offset((o * ny + offset) * inner),
            src=x.data.unsafe_offset(o * nx * inner),
            count=nx * inner,
        )


# @op expand
def expand(x: Tensor, shape_in: List[Int]) -> Tensor:
    """Broadcast x to `shape` (materialised; -1 keeps the input size)."""
    var shape = shape_in.copy()
    var r = len(shape)
    var rx = x.rank()
    for i in range(r):
        if shape[i] == -1:
            shape[i] = x.shape[i - (r - rx)]
    var st = List[Int](length=r, fill=0)
    for i in range(r):
        if i >= r - rx:
            var j = i - (r - rx)
            if x.shape[j] != 1:
                st[i] = x.strides[j]
    var y = Tensor(shape)
    var idx = List[Int](length=r, fill=0)
    var src = 0
    for o in range(y.numel):
        y.data[unsafe_offset=o] = x.data[unsafe_offset=src]
        var k = r - 1
        while k >= 0:
            idx[k] += 1
            src += st[k]
            if idx[k] < shape[k]:
                break
            src -= st[k] * shape[k]
            idx[k] = 0
            k -= 1
    return y^


# @op pad
def constant_pad(x: Tensor, pads: List[Int], value: Float32) -> Tensor:
    """torch.nn.functional.pad semantics: pads = [last_lo, last_hi, prev_lo, ...]."""
    var r = x.rank()
    var lo = List[Int](length=r, fill=0)
    var oshape = x.shape.copy()
    for i in range(len(pads) // 2):
        var d = r - 1 - i
        lo[d] = pads[2 * i]
        oshape[d] = x.shape[d] + pads[2 * i] + pads[2 * i + 1]
    var y = Tensor.full(oshape, value)
    var ost = contiguous_strides(oshape)
    var idx = List[Int](length=r, fill=0)
    for s in range(x.numel):
        var ok = True
        var dst = 0
        for d in range(r):
            var o = idx[d] + lo[d]
            if o < 0 or o >= oshape[d]:
                ok = False
            dst += o * ost[d]
        if ok:
            y.data[unsafe_offset=dst] = x.data[unsafe_offset=s]
        var k = r - 1
        while k >= 0:
            idx[k] += 1
            if idx[k] < x.shape[k]:
                break
            idx[k] = 0
            k -= 1
    return y^


# @op one_hot
def one_hot(idx: Tensor, num_classes: Int) -> Tensor:
    """Convert integer indices (stored as float32) to one-hot [*, num_classes]."""
    var oshape = idx.shape.copy()
    oshape.append(num_classes)
    var y = Tensor.zeros(oshape)
    for i in range(idx.numel):
        var k = Int(idx.data[unsafe_offset=i])
        if k >= 0 and k < num_classes:
            y.data[unsafe_offset=i * num_classes + k] = 1.0
    return y^


# @op repeat
def repeat(x: Tensor, repeats: List[Int]) -> Tensor:
    """PyTorch Tensor.repeat semantics: tile `x` along each dimension."""
    var r = len(repeats)
    var rx = x.rank()
    if r == 0:
        return x.copy()
    var pad = r - rx
    var xshape = List[Int](length=r, fill=1)
    var xst = List[Int](length=r, fill=0)
    var oshape = List[Int](length=r, fill=1)
    for i in range(r):
        var xd = x.shape[i - pad] if i >= pad else 1
        xshape[i] = xd
        xst[i] = x.strides[i - pad] if i >= pad else 0
        oshape[i] = xd * repeats[i]
    var y = Tensor(oshape)
    if y.numel == 0:
        return y^
    var inner_x = xshape[r - 1]
    var inner_rep = repeats[r - 1]
    var inner_out = oshape[r - 1]
    var outer = y.numel // inner_out
    var idx = List[Int](length=max(r - 1, 1), fill=0)
    for o in range(outer):
        var src = 0
        for d in range(r - 1):
            src += (idx[d] % xshape[d]) * xst[d]
        var yp = y.data.unsafe_offset(o * inner_out)
        var xp = x.data.unsafe_offset(src)
        for rep in range(inner_rep):
            unsafe_memcpy(dest=yp.unsafe_offset(rep * inner_x), src=xp, count=inner_x)
        var k = r - 2
        while k >= 0:
            idx[k] += 1
            if idx[k] < oshape[k]:
                break
            idx[k] = 0
            k -= 1
    return y^

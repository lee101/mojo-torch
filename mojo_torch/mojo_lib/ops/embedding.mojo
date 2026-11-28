# Embedding lookup. Index tensors are carried as float32 (exact below 2^24).
from std.memory import unsafe_memcpy
from tensor import Tensor, FPtr

# @op embedding
def embedding(w: Tensor, idx: Tensor) -> Tensor:
    var D = w.shape[1]
    var oshape = idx.shape.copy()
    oshape.append(D)
    var y = Tensor(oshape)
    for i in range(idx.numel):
        var row = Int(idx.get(i))
        unsafe_memcpy(dest=y.data.unsafe_offset(i * D), src=w.data.unsafe_offset(row * D), count=D)
    return y^

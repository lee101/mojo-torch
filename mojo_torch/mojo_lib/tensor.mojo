# mojo-torch runtime tensor.
#
# A Tensor owns a heap float32 buffer plus a shape and contiguous (row-major)
# strides. Every op in `ops/` produces a fresh contiguous tensor; view-like ops
# either move the buffer (reshape) or materialise a copy (permute/slice).
from std.memory.alloc import unsafe_alloc
from std.memory import unsafe_memcpy, unsafe_memset_zero

comptime FPtr = Pointer[Float32, MutUntrackedOrigin]


def shp(*dims: Int) -> List[Int]:
    """Build a shape list: `shp(1, 16, 20)`."""
    var s = List[Int]()
    for d in dims:
        s.append(d)
    return s^


def numel_of(shape: List[Int]) -> Int:
    var n = 1
    for i in range(len(shape)):
        n *= shape[i]
    return n


def contiguous_strides(shape: List[Int]) -> List[Int]:
    var r = len(shape)
    var st = List[Int](length=r, fill=1)
    var acc = 1
    for i in range(r - 1, -1, -1):
        st[i] = acc
        acc *= shape[i]
    return st^


def infer_shape(shape: List[Int], numel: Int) -> List[Int]:
    """Resolve a single -1 entry in `shape` so that prod(shape) == numel."""
    var out = shape.copy()
    var known = 1
    var neg = -1
    for i in range(len(out)):
        if out[i] == -1:
            neg = i
        else:
            known *= out[i]
    if neg >= 0:
        out[neg] = numel // known if known != 0 else 0
    return out^


struct Tensor(Movable):
    var data: FPtr
    var shape: List[Int]
    var strides: List[Int]
    var numel: Int
    var owned: Bool

    def __init__(out self, shape: List[Int]):
        self.numel = numel_of(shape)
        self.shape = shape.copy()
        self.strides = contiguous_strides(shape)
        self.data = unsafe_alloc[Float32](
            self.numel if self.numel > 0 else 1, alignment=64
        )
        self.owned = True

    def __init__(out self, *, unsafe_data: FPtr, shape: List[Int], owned: Bool):
        self.numel = numel_of(shape)
        self.shape = shape.copy()
        self.strides = contiguous_strides(shape)
        self.data = unsafe_data
        self.owned = owned

    def __deinit__(deinit self):
        if self.owned:
            self.data.unsafe_free()

    @staticmethod
    def view_external(addr: Int, shape: List[Int]) -> Tensor:
        """Zero-copy non-owning view over a caller-owned contiguous float32 buffer."""
        return Tensor(
            unsafe_data=FPtr(unsafe_from_address=addr),
            shape=shape,
            owned=False,
        )

    @staticmethod
    def zeros(shape: List[Int]) -> Tensor:
        var t = Tensor(shape)
        if t.numel > 0:
            unsafe_memset_zero(t.data, t.numel)
        return t^

    @staticmethod
    def full(shape: List[Int], v: Float32) -> Tensor:
        var t = Tensor(shape)
        for i in range(t.numel):
            t.data[unsafe_offset=i] = v
        return t^

    def copy(self) -> Tensor:
        var t = Tensor(self.shape)
        if self.numel > 0:
            unsafe_memcpy(dest=t.data, src=self.data, count=self.numel)
        return t^

    def reshaped(var self, shape: List[Int]) -> Tensor:
        """Reinterpret the (contiguous) buffer with a new shape; no copy, preserves ownership."""
        self.shape = infer_shape(shape, self.numel)
        self.strides = contiguous_strides(self.shape)
        return self^

    @inline(.always)
    def rank(self) -> Int:
        return len(self.shape)

    @inline(.always)
    def dim(self, i: Int) -> Int:
        return self.shape[i if i >= 0 else i + len(self.shape)]

    @inline(.always)
    def get(self, i: Int) -> Float32:
        return self.data[unsafe_offset=i]

    @inline(.always)
    def set(self, i: Int, v: Float32):
        self.data[unsafe_offset=i] = v

    def shape_str(self) -> String:
        var s = String("[")
        for i in range(len(self.shape)):
            if i > 0:
                s += ", "
            s += String(self.shape[i])
        return s + "]"


def norm_dim(d: Int, rank: Int) -> Int:
    return d if d >= 0 else d + rank

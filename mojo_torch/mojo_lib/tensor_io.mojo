# Reader/writer for the mojo-torch tensor file format ("MTW1").
#
# Layout (all integers little-endian uint32):
#   magic   "MTW1" (4 bytes)
#   version 1
#   count   number of tensors
#   repeated `count` times:
#     name_len, name (utf-8, name_len bytes)
#     rank, dims[rank]
#     data: prod(dims) float32 little-endian values
from std.memory import unsafe_memcpy
from tensor import Tensor, FPtr


struct TensorFile(Movable):
    var bytes: List[UInt8]
    var pos: Int
    var count: Int
    var read_count: Int

    def __init__(out self, path: String) raises:
        var f = open(path, "r")
        self.bytes = f.read_bytes()
        f.close()
        self.pos = 0
        self.count = 0
        self.read_count = 0
        if len(self.bytes) < 12:
            raise Error("tensor file too small: " + path)
        if (
            self.bytes[0] != 77
            or self.bytes[1] != 84
            or self.bytes[2] != 87
            or self.bytes[3] != 49
        ):
            raise Error("bad magic (expected MTW1): " + path)
        self.pos = 8
        self.count = Int(self._u32())

    def _u32(mut self) -> UInt32:
        var p = self.pos
        var v = (
            UInt32(self.bytes[p])
            | (UInt32(self.bytes[p + 1]) << 8)
            | (UInt32(self.bytes[p + 2]) << 16)
            | (UInt32(self.bytes[p + 3]) << 24)
        )
        self.pos += 4
        return v

    def next(mut self) raises -> Tensor:
        if self.read_count >= self.count:
            raise Error("tensor file: no more tensors")
        var nlen = Int(self._u32())
        self.pos += nlen
        var rank = Int(self._u32())
        var shape = List[Int]()
        for _ in range(rank):
            shape.append(Int(self._u32()))
        var t = Tensor(shape)
        if self.pos + t.numel * 4 > len(self.bytes):
            raise Error("tensor file truncated")
        var src = self.bytes.unsafe_ptr().unsafe_offset(self.pos)
        unsafe_memcpy(dest=t.data.unsafe_bitcast[UInt8](), src=src, count=t.numel * 4)
        self.pos += t.numel * 4
        self.read_count += 1
        return t^

    def expect(mut self, shape: List[Int]) raises -> Tensor:
        var t = self.next()
        var ok = len(shape) == t.rank()
        if ok:
            for i in range(len(shape)):
                if shape[i] != t.shape[i]:
                    ok = False
        if not ok:
            raise Error("weight shape mismatch: got " + t.shape_str())
        return t^


def _put_u32(mut out: List[UInt8], v: Int):
    out.append(UInt8(v & 255))
    out.append(UInt8((v >> 8) & 255))
    out.append(UInt8((v >> 16) & 255))
    out.append(UInt8((v >> 24) & 255))


def write_tensors(path: String, tensors: List[Tensor]) raises:
    var out = List[UInt8]()
    out.append(77)
    out.append(84)
    out.append(87)
    out.append(49)
    _put_u32(out, 1)
    _put_u32(out, len(tensors))
    for i in range(len(tensors)):
        ref t = tensors[i]
        var name = "out" + String(i)
        _put_u32(out, name.byte_length())
        for b in name.as_bytes():
            out.append(b)
        _put_u32(out, t.rank())
        for d in range(t.rank()):
            _put_u32(out, t.shape[d])
        var base = len(out)
        out.resize(base + t.numel * 4, 0)
        unsafe_memcpy(
            dest=out.unsafe_ptr().unsafe_offset(base),
            src=t.data.unsafe_bitcast[UInt8](),
            count=t.numel * 4,
        )
    var f = open(path, "w")
    f.write_bytes(out)
    f.close()

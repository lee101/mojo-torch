"""The mojo-torch tensor file format ("MTW1").

Layout (all integers are little-endian uint32)::

    magic    b"MTW1"
    version  1
    count    number of tensors
    repeated `count` times:
        name_len, name (utf-8)
        rank, dims[rank]
        data     prod(dims) float32 values, little-endian, row-major

The same format is used for model weights (``weights.bin``) and for the
input / output files of the generated ``main.mojo`` CLI.
"""
from __future__ import annotations

import struct
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

MAGIC = b"MTW1"
VERSION = 1


def write_tensors(path: str | Path, tensors: Iterable[tuple[str, np.ndarray]]) -> int:
    """Write named arrays (cast to float32). Returns the number of bytes."""
    tensors = list(tensors)
    parts = [MAGIC, struct.pack("<II", VERSION, len(tensors))]
    for name, arr in tensors:
        a = np.asarray(arr, dtype="<f4", order="C")
        nb = name.encode("utf-8")
        parts.append(struct.pack("<I", len(nb)))
        parts.append(nb)
        parts.append(struct.pack("<I", a.ndim))
        parts.append(struct.pack(f"<{a.ndim}I", *a.shape) if a.ndim else b"")
        parts.append(a.tobytes())
    blob = b"".join(parts)
    Path(path).write_bytes(blob)
    return len(blob)


def read_tensors(path: str | Path) -> list[tuple[str, np.ndarray]]:
    buf = Path(path).read_bytes()
    if buf[:4] != MAGIC:
        raise ValueError(f"{path}: bad magic {buf[:4]!r}")
    version, count = struct.unpack_from("<II", buf, 4)
    if version != VERSION:
        raise ValueError(f"{path}: unsupported version {version}")
    pos = 12
    out = []
    for _ in range(count):
        (nlen,) = struct.unpack_from("<I", buf, pos)
        pos += 4
        name = buf[pos : pos + nlen].decode("utf-8")
        pos += nlen
        (rank,) = struct.unpack_from("<I", buf, pos)
        pos += 4
        dims = struct.unpack_from(f"<{rank}I", buf, pos) if rank else ()
        pos += 4 * rank
        n = int(np.prod(dims)) if rank else 1
        arr = np.frombuffer(buf, dtype="<f4", count=n, offset=pos).reshape(dims).copy()
        pos += 4 * n
        out.append((name, arr))
    return out


def write_inputs(path: str | Path, arrays: Sequence[np.ndarray]) -> None:
    write_tensors(path, [(f"in{i}", a) for i, a in enumerate(arrays)])


def read_outputs(path: str | Path) -> list[np.ndarray]:
    return [a for _, a in read_tensors(path)]

import json
import struct
from pathlib import Path

import numpy as np

from inference_engine.tensor import Tensor

DTYPES = {"F32": np.float32, "I32": np.int32}


def load_tensors(path: Path) -> dict[str, Tensor]:
    """Reads every tensor in a safetensors file, with all of its numbers."""
    with path.open("rb") as f:
        header_len = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(header_len))
        data = f.read()

    tensors: dict[str, Tensor] = {}
    view = memoryview(data)
    for name, info in header.items():
        if name == "__metadata__":
            continue
        start, end = (int(x) for x in info["data_offsets"])
        raw = view[start:end]
        shape = tuple(int(x) for x in info["shape"])
        # A view of the file's bytes as numbers. It doesn't copy them, so even
        # GPT-2's 548 MB of weights fit in memory.
        dtype = DTYPES.get(info["dtype"])
        if dtype is None:
            raise ValueError(f"unsupported dtype {info['dtype']}")
        arr = np.frombuffer(raw, dtype=dtype).reshape(shape)
        tensors[name] = Tensor(shape, arr)
    return tensors

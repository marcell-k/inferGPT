import json
import struct
from pathlib import Path
from typing import Literal

from inference_engine.tensor import Tensor

type DType = Literal["F32", "I32"]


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
        match info["dtype"]:
            case "F32":
                # tensors[name] = {"dtype": "F32", "shape": shape, "values": raw.cast("f")}
                tensors[name] = Tensor(shape, raw.cast("f"))
            case "I32":
                # tensors[name] = {"dtype": "I32", "shape": shape, "values": raw.cast("i")}
                tensors[name] = Tensor(shape, raw.cast("i"))
            case other:
                raise ValueError(f"unsupported dtype {other}")
    return tensors

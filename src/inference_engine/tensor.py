from dataclasses import dataclass
from typing import overload

import numpy as np
from numpy.typing import NDArray

type Array = NDArray[np.float32]


@dataclass(frozen=True, slots=True)
class Tensor:
    shape: tuple[int, ...]
    values: Array

    def __post_init__(self) -> None:
        if self.values.shape != self.shape:
            raise ValueError(f"values shape {self.values.shape} != declared {self.shape}")

    def row(self, i: int) -> Array:
        return self.values[i]

    def at(self, i: int, j: int) -> float:
        return float(self.values[i, j])

    def slice_cols(self, start: int, stop: int) -> Tensor:
        out = self.values[:, start:stop]  # view, no copy
        return Tensor(out.shape, out)

    @overload
    def __add__(self, other: float) -> Tensor: ...
    @overload
    def __add__(self, other: Tensor) -> Tensor: ...
    def __add__(self, other: float | Tensor) -> Tensor:
        if isinstance(other, int | float):
            return Tensor(self.shape, self.values + other)

        if isinstance(other, Tensor):
            if self.shape != other.shape and other.shape != self.shape[-1:]:
                raise ValueError(f"can't add {other.shape} to {self.shape}")
            # Same shape = residual. (n,) = per-column bias, numpy broadcasts it.
            return Tensor(self.shape, self.values + other.values)

        return NotImplemented

    @overload
    def __mul__(self, other: float) -> Tensor: ...
    @overload
    def __mul__(self, other: Tensor) -> Tensor: ...
    def __mul__(self, other: float | Tensor) -> Tensor:
        if isinstance(other, float):
            return Tensor(self.shape, self.values * other)

        if isinstance(other, Tensor):
            if self.shape != other.shape:
                raise ValueError(f"shape mismatch: {self.shape} * {other.shape}")
            return Tensor(self.shape, self.values * other.values)

        return NotImplemented

    @property
    def T(self) -> Tensor:
        """Transpose: (rows, cols) -> (cols, rows)."""
        t = self.values.T
        return Tensor(t.shape, t)

    def __matmul__(self, other: object) -> Tensor:
        if not isinstance(other, Tensor):
            return NotImplemented
        if self.shape[1] != other.shape[0]:
            raise ValueError(f"shape mismatch: {self.shape} @ {other.shape}")
        out = self.values @ other.values
        return Tensor(out.shape, out)

    def __repr__(self) -> str:
        n = 5
        values = self.values.ravel()
        head = ", ".join(f"{v:.4f}" for v in values[:n])
        more = ", ..." if len(values) > n else ""
        return f"Tensor(shape={self.shape}, values=[{head}{more}])"

    @classmethod
    def from_rows(cls, rows: list[list[float]]) -> Tensor:
        """Build a 2-D tensor from JSON-style rows."""
        if not rows:
            return cls((0, 0), np.zeros((0, 0), dtype=np.float32))
        values = np.asarray(rows, dtype=np.float32)  # ragged rows raise ValueError
        if values.ndim != 2:
            raise ValueError("all rows must have the same length")
        return cls(values.shape, values)


def input_embeddings(tensors: dict[str, Tensor], tokens: list[int], start: int = 0) -> Tensor:
    """Hidden state at layer 0 for tokens placed from position `start` onward."""
    ids = np.asarray(tokens, dtype=np.intp)
    values = (
        tensors["wte.weight"].values[ids]
        + tensors["wpe.weight"].values[start : start + len(tokens)]
    )
    return Tensor(values.shape, values)

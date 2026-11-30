from dataclasses import dataclass
from typing import overload


@dataclass(frozen=True, slots=True)
class Tensor:
    shape: tuple[int, ...]
    values: list[float]

    def row(self, i: int) -> list[float]:
        d = self.shape[1]
        return self.values[i * d : (i + 1) * d]

    def at(self, i: int, j: int) -> float:
        return self.values[i * self.shape[1] + j]

    def slice_cols(self, start: int, stop: int) -> Tensor:
        m, n = self.shape
        out: list[float] = []
        for i in range(m):
            out.extend(self.values[i * n + start : i * n + stop])
        return Tensor((m, stop - start), out)

    @overload
    def __add__(self, other: float) -> Tensor: ...
    @overload
    def __add__(self, other: Tensor) -> Tensor: ...
    def __add__(self, other: float | Tensor) -> Tensor:
        if isinstance(other, float):
            return Tensor(self.shape, [v + other for v in self.values])

        if isinstance(other, Tensor):
            if self.shape == other.shape:
                # Same-shape elementwise add, used for residual connections.
                return Tensor(
                    self.shape, [a + b for a, b in zip(self.values, other.values, strict=True)]
                )

            # Otherwise `other` is a per-column bias: (n,) broadcast over (m, n).
            m, n = self.shape
            if other.shape != (n,):
                raise ValueError(f"bias shape {other.shape} doesn't match {n} columns")
            b = other.values
            return Tensor(
                (m, n), [self.values[i * n + j] + b[j] for i in range(m) for j in range(n)]
            )

        return NotImplemented

    @overload
    def __mul__(self, other: float) -> Tensor: ...
    @overload
    def __mul__(self, other: Tensor) -> Tensor: ...
    def __mul__(self, other: float | Tensor) -> Tensor:
        if isinstance(other, float):
            return Tensor(self.shape, [a * other for a in self.values])

        if isinstance(other, Tensor):
            if self.shape != other.shape:
                raise ValueError(f"shape mismatch: {self.shape} + {other.shape}")
            return Tensor(
                self.shape, [a * b for a, b in zip(self.values, other.values, strict=True)]
            )

        return NotImplemented

    @property
    def T(self) -> Tensor:
        """Transpose: (rows, cols) -> (cols, rows)."""
        m, n = self.shape
        out = [0.0] * (m * n)
        for i in range(m):
            for j in range(n):
                out[j * m + i] = self.values[i * n + j]
        return Tensor((n, m), out)

    def __matmul__(self, other: object) -> Tensor:
        if not isinstance(other, Tensor):
            return NotImplemented
        m, k = self.shape
        k2, n = other.shape
        if k != k2:
            raise ValueError(f"shape mismatch: {self.shape} @ {other.shape}")

        a, b = self.values, other.values
        out = [0.0] * (m * n)
        for i in range(m):
            for p in range(k):
                a_ip = a[i * k + p]
                b_row = p * n
                o_row = i * n
                for j in range(n):
                    out[o_row + j] += a_ip * b[b_row + j]
        return Tensor((m, n), out)

    def __repr__(self) -> str:
        n = 5
        head = ", ".join(f"{v:.4f}" for v in self.values[:n])
        more = ", ..." if len(self.values) > n else ""
        return f"Tensor(shape={self.shape}, values=[{head}{more}])"

    @classmethod
    def from_rows(cls, rows: list[list[float]]) -> Tensor:
        """Build a 2-D tensor from JSON-style rows."""
        if not rows:
            return cls((0, 0), [])
        width = len(rows[0])
        if any(len(row) != width for row in rows):
            raise ValueError("all rows must have the same length")
        return cls((len(rows), width), [float(v) for row in rows for v in row])


def input_embeddings(tensors: dict[str, Tensor], tokens: list[int], start: int = 0) -> Tensor:
    """Hidden state at layer 0 for tokens placed from position `start` onward."""
    wte = tensors["wte.weight"]
    wpe = tensors["wpe.weight"]
    d = wte.shape[1]

    values: list[float] = []
    for i, tok in enumerate(tokens):
        token_vector = wte.values[tok * d : (tok + 1) * d]
        position_vector = wpe.values[(start + i) * d : (start + i + 1) * d]
        values.extend(t + p for t, p in zip(token_vector, position_vector, strict=True))
    return Tensor(shape=(len(tokens), d), values=values)

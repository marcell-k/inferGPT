import math

from inference_engine.tensor import Tensor, input_embeddings

type LayerCache = tuple[list[list[float]], list[list[float]]]
type KVCache = list[LayerCache]


def empty_cache(config: dict[str, str]) -> KVCache:
    """One pair of per-head key/value lists for each layer."""
    n_layer = int(config["n_layer"])
    n_heads = int(config["n_head"])
    return [([[] for _ in range(n_heads)], [[] for _ in range(n_heads)]) for _ in range(n_layer)]


def attention(
    x: Tensor,
    keys: list[list[float]],
    values: list[list[float]],
    c_attn_w: Tensor,
    c_attn_b: Tensor,
    c_proj_w: Tensor,
    c_proj_b: Tensor,
    n_heads: int,
) -> Tensor:
    _, d = x.shape
    if d % n_heads != 0:
        raise ValueError(f"d={d} not divisible by n_heads={n_heads}")
    d_head = d // n_heads
    qkv = x @ c_attn_w + c_attn_b  # (seq, 3d)
    q, k, v = split_qkv(qkv)  # each (seq, d)

    outputs = []
    for h in range(n_heads):
        lo, hi = h * d_head, (h + 1) * d_head
        head_keys = keys[h]
        head_values = values[h]
        cache_len = len(head_keys)

        for i in range(x.shape[0]):
            head_keys.append(k.row(i)[lo:hi])
            head_values.append(v.row(i)[lo:hi])

        # Score the new rows against every cached key, including their own.
        all_keys = Tensor.from_rows(head_keys)
        head_scores = scale(q.slice_cols(lo, hi) @ all_keys.T, 1 / math.sqrt(d_head))
        weights = softmax_rows(causal_mask(head_scores, cache_len))
        outputs.append(weights @ Tensor.from_rows(head_values))  # (seq, d_head)

    merged = concat_cols(outputs)  # (seq, d)
    return merged @ c_proj_w + c_proj_b


def mlp(
    x: Tensor,
    ln_2_w: Tensor,
    ln_2_b: Tensor,
    fc_w: Tensor,
    fc_b: Tensor,
    mlp_proj_w: Tensor,
    mlp_proj_b: Tensor,
) -> Tensor:
    """One GPT-2 MLP sublayer: layer norm, c_fc + GELU, c_proj, residual add."""
    h = layer_norm_row(x, ln_2_w, ln_2_b)  # (seq, n_embd)
    h = h @ fc_w + fc_b  # (seq, 4 * n_embd)
    h = Tensor(h.shape, [gelu(v) for v in h.values])  # (seq, 4 * n_embd)
    return x + (h @ mlp_proj_w + mlp_proj_b)  # (seq, n_embd)


def block(
    x: Tensor,
    keys: list[list[float]],
    values: list[list[float]],
    ln_1_w: Tensor,
    ln_1_b: Tensor,
    attn_w: Tensor,
    attn_b: Tensor,
    attn_proj_w: Tensor,
    attn_proj_b: Tensor,
    ln_2_w: Tensor,
    ln_2_b: Tensor,
    fc_w: Tensor,
    fc_b: Tensor,
    mlp_proj_w: Tensor,
    mlp_proj_b: Tensor,
    n_heads: int,
) -> Tensor:
    """One GPT-2 block: attention then MLP, each on a normalized copy with a residual add."""
    x = x + attention(
        layer_norm_row(x, ln_1_w, ln_1_b),
        keys,
        values,
        attn_w,
        attn_b,
        attn_proj_w,
        attn_proj_b,
        n_heads,
    )  # (seq, n_embd)
    return mlp(x, ln_2_w, ln_2_b, fc_w, fc_b, mlp_proj_w, mlp_proj_b)  # (seq, n_embd)


def run_blocks(
    rows: Tensor, tensors: dict[str, Tensor], config: dict[str, str], cache: KVCache
) -> Tensor:
    """Run new rows through every layer, extending each layer's key/value cache."""
    n_layer = int(config["n_layer"])
    n_heads = int(config["n_head"])

    for i in range(n_layer):
        p = f"h.{i}."
        keys, values = cache[i]
        rows = block(
            rows,
            keys,
            values,
            tensors[p + "ln_1.weight"],
            tensors[p + "ln_1.bias"],
            tensors[p + "attn.c_attn.weight"],
            tensors[p + "attn.c_attn.bias"],
            tensors[p + "attn.c_proj.weight"],
            tensors[p + "attn.c_proj.bias"],
            tensors[p + "ln_2.weight"],
            tensors[p + "ln_2.bias"],
            tensors[p + "mlp.c_fc.weight"],
            tensors[p + "mlp.c_fc.bias"],
            tensors[p + "mlp.c_proj.weight"],
            tensors[p + "mlp.c_proj.bias"],
            n_heads=n_heads,
        )

    return rows


def softmax_rows(tensor: Tensor) -> Tensor:
    m, _n = tensor.shape
    out: list[float] = []
    for i in range(m):
        row = tensor.row(i)
        peak = max(row)  # subtract max for numerical stability
        exps = [math.exp(x - peak) for x in row]  # exp(-inf - peak) = 0.0
        total = sum(exps)
        out.extend(e / total for e in exps)
    return Tensor(tensor.shape, out)


def layer_norm_row(tensor: Tensor, weight: Tensor, bias: Tensor) -> Tensor:
    """Normalize each row to mean 0 and variance 1, then scale and shift it."""
    m, n = tensor.shape
    if weight.shape != (n,) or bias.shape != (n,):
        raise ValueError(f"layer norm weight/bias must have shape ({n},)")
    out: list[float] = []
    eps = 0.00001
    for i in range(m):
        row = tensor.row(i)
        mean = sum(row) / n
        var = sum((x - mean) ** 2 for x in row) / n
        out.extend(
            (x - mean) / math.sqrt(var + eps) * weight.values[j] + bias.values[j]
            for j, x in enumerate(row)
        )
    return Tensor(tensor.shape, out)


def sample_token(logits: list[float], temperature: float, top_p: float, r: float) -> int:
    p = softmax_logits(logits, temperature)

    # Highest probability first; lower id first on a tie. Tokens with p == 0
    # can never be selected; dropping them makes top_p == 1 match the note.
    order = sorted((i for i, x in enumerate(p) if x > 0), key=lambda i: (-p[i], i))

    # Nucleus: smallest prefix with cumulative >= top_p.
    total = 0.0
    n = 0
    for i in order:
        total += p[i]
        n += 1
        if total >= top_p:
            break

    # Sample over kept prefix. Scale r, skip renormalizing.
    target = r * total
    running = 0.0
    for i in order[:n]:
        running += p[i]
        if running > target:  # strict >, per spec
            return i
    return order[n - 1]  # guard for r near 1.0


# --- helpers ---
def gelu(x: float) -> float:
    return 0.5 * x * (1 + math.tanh(math.sqrt(2 / math.pi) * (x + 0.044715 * math.pow(x, 3))))


def split_qkv(qkv: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    _, n = qkv.shape
    if n % 3 != 0:
        raise ValueError(f"QKV columns must be divisible by 3, got {qkv.shape}")
    d = n // 3
    return qkv.slice_cols(0, d), qkv.slice_cols(d, 2 * d), qkv.slice_cols(2 * d, 3 * d)


def scale(t: Tensor, factor: float) -> Tensor:
    return Tensor(t.shape, [x * factor for x in t.values])


def concat_cols(tensors: list[Tensor]) -> Tensor:
    m = tensors[0].shape[0]
    out: list[float] = []
    for i in range(m):
        for t in tensors:
            n = t.shape[1]
            out.extend(t.values[i * n : (i + 1) * n])
    return Tensor((m, sum(t.shape[1] for t in tensors)), out)


def causal_mask(scores: Tensor, offset: int = 0) -> Tensor:
    """Mask future keys. `offset` is how many cached rows precede these queries."""
    m, n = scores.shape
    values = list(scores.values)
    for i in range(m):
        for j in range(i + 1 + offset, n):  # future positions
            values[i * n + j] = float("-inf")
    return Tensor(scores.shape, values)


def logits_from_hidden(row: list[float], tensors: dict[str, Tensor]) -> list[float]:
    """Apply the final layer norm and project one hidden row onto the vocabulary."""
    last = layer_norm_row(
        Tensor((1, len(row)), list(row)), tensors["ln_f.weight"], tensors["ln_f.bias"]
    ).row(0)
    wte = tensors["wte.weight"]
    return [math.sumprod(last, wte.row(t)) for t in range(wte.shape[0])]


def compute_logits(
    tensors: dict[str, Tensor], config: dict[str, str], tokens: list[int]
) -> list[float]:
    cache = empty_cache(config)
    rows = run_blocks(input_embeddings(tensors, tokens), tensors, config, cache)
    return logits_from_hidden(rows.row(rows.shape[0] - 1), tensors)


def softmax_logits(logits: list[float], temperature: float) -> list[float]:
    scaled = [x / temperature for x in logits]
    peak = max(scaled)
    exps = [math.exp(x - peak) for x in scaled]
    total = sum(exps)
    return [x / total for x in exps]

# inference-engine

GPT-2 inference in NumPy, built by following the [Build your own Inference Engine](https://app.codecrafters.io/courses/inference-engine/overview).

```bash
    uv run inference-engine generate "The capital of France is"
    uv run inference-engine generate "Roses are red," --count 40 --temperature 0.8 --top-p 0.9 --seed 1
    uv run inference-engine generate "Paris, the capital of France, is" --count 200 --temperature 0.8 --top-p 0.9
```

## Model files

The weights and tokenizer are not in the repo (`gpt2/` is in `.gitignore`). Put these
files in a `gpt2/` folder in the project root:

| File | Source | Used for |
| --- | --- | --- |
| `model.safetensors` | [openai-community/gpt2](https://huggingface.co/openai-community/gpt2/tree/main) | weights (GPT-2 small, 124M, float32, ~548 MB) |
| `config.json` | [openai-community/gpt2](https://huggingface.co/openai-community/gpt2/tree/main) | `n_layer`, `n_head`, `n_embd`, `n_positions` |
| `vocab.json` | [openai-community/gpt2](https://huggingface.co/openai-community/gpt2/tree/main) | tokenizer vocabulary |
| `merges.txt` | [openai-community/gpt2](https://huggingface.co/openai-community/gpt2/tree/main) | tokenizer BPE merges |

Download the four Hugging Face files:

```bash
mkdir -p gpt2 && cd gpt2
for f in model.safetensors config.json vocab.json merges.txt; do
  curl -L -O "https://huggingface.co/openai-community/gpt2/resolve/main/$f"
done
```
### `tokens.json`

Only needed for `generate` with token ids instead of a text prompt
(`generate --ids ids.json`). Text prompts take their settings from the CLI flags instead.
Leave out `temperature` for greedy decoding.

```json
{ "count": 50, "temperature": 0.8, "top_p": 0.9 }
```

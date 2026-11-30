import argparse
from pathlib import Path

from inference_engine.safetensors import load_tensors


def parse_tokens(raw: str) -> list[int]:
    """Accept inline ids like "[1, 2]" or a path to a JSON array."""
    path = Path(raw)
    if path.is_file():
        raw = path.read_text()
    text = raw.strip().removeprefix("[").removesuffix("]")
    if not text:
        return []
    return list(map(int, text.split(",")))


def main():
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)

    inspect_parser = subparsers.add_parser("inspect")
    inspect_parser.add_argument("--path", default="gpt2/model.safetensors")

    embed_parser = subparsers.add_parser("embed")
    embed_parser.add_argument("--path", default="gpt2/model.safetensors")
    embed_parser.add_argument("--tokens", required=True)

    attn_parser = subparsers.add_parser("attn")
    attn_parser.add_argument("--model", default="gpt2/model.safetensors")
    attn_parser.add_argument("--config", default="gpt2/config.json")
    attn_parser.add_argument("layer", type=int)
    attn_parser.add_argument("input")

    block_parser = subparsers.add_parser("block")
    block_parser.add_argument("--model", default="gpt2/model.safetensors")
    block_parser.add_argument("--config", default="gpt2/config.json")
    block_parser.add_argument("--layer", type=int, required=True)
    block_parser.add_argument("--input", required=True)

    logits_parser = subparsers.add_parser("logits")
    logits_parser.add_argument("files", nargs="*", metavar="file")
    logits_parser.add_argument("--model", default="gpt2/model.safetensors")
    logits_parser.add_argument("--config", default="gpt2/config.json")
    logits_parser.add_argument("--ids")
    logits_parser.add_argument("--tokens")

    generate_parser = subparsers.add_parser("generate")
    generate_parser.add_argument("files", nargs="*", metavar="file")
    generate_parser.add_argument("--model", default="gpt2/model.safetensors")
    generate_parser.add_argument("--config", default="gpt2/config.json")
    generate_parser.add_argument("--ids")
    generate_parser.add_argument("--tokens")
    generate_parser.add_argument("--tokensconfig", default="gpt2/tokens.json")
    generate_parser.add_argument("--count", type=int, default=50)
    generate_parser.add_argument("--temperature", type=float, default=0.8)
    generate_parser.add_argument("--top-p", type=float, default=0.9)
    generate_parser.add_argument("--seed", type=int)

    args = parser.parse_args()

    match args.command:
        case "inspect":
            from inference_engine.commands import inspect_command

            inspect_command(load_tensors(Path(args.path)))

        case "embed":
            from inference_engine.commands import embed_command

            embed_command(load_tensors(Path(args.path)), parse_tokens(args.tokens))

        case "attn":
            from inference_engine.commands import attn_command

            attn_command(load_tensors(Path(args.model)), args.config, args.layer, args.input)

        case "block":
            from inference_engine.commands import block_command

            block_command(load_tensors(Path(args.model)), args.config, args.layer, args.input)

        case "logits":
            from inference_engine.commands import logits_command

            if args.files:
                if len(args.files) != 3:
                    parser.error("logits expects: <model> <config> <ids.json>")
                model_path, config_path, ids = args.files
            else:
                ids = args.ids or args.tokens
                if ids is None:
                    parser.error("logits needs <ids.json> or --ids/--tokens")
                model_path, config_path = args.model, args.config
            logits_command(load_tensors(Path(model_path)), config_path, parse_tokens(ids))

        case "generate":
            from inference_engine.commands import generate_command, text_command

            if len(args.files) == 1 and args.ids is None and args.tokens is None:
                text_command(
                    load_tensors(Path(args.model)),
                    args.config,
                    Path(args.model).parent,
                    args.files[0],
                    args.count,
                    args.temperature,
                    args.top_p,
                    args.seed,
                )
                return
            if args.files:
                if len(args.files) != 4:
                    parser.error("generate expects: <model> <config> <ids.json> <tokens.json>")
                model_path, config_path, ids, tokens_path = args.files
            else:
                ids = args.ids or args.tokens
                if ids is None:
                    parser.error("generate needs <ids.json> or --ids/--tokens")
                model_path, config_path, tokens_path = args.model, args.config, args.tokensconfig
                # Also allow `--ids ids.json --tokens tokens.json`.
                if args.ids is not None and args.tokens is not None and Path(args.tokens).is_file():
                    tokens_path = args.tokens
            generate_command(
                load_tensors(Path(model_path)),
                config_path,
                parse_tokens(ids),
                tokens_path,
            )


if __name__ == "__main__":
    main()

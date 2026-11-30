import argparse
from pathlib import Path

from inference_engine.safetensors import load_tensors


def parse_tokens(raw: str) -> list[int]:
    text = raw.strip().removeprefix("[").removesuffix("]")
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
    logits_parser.add_argument("--model", default="gpt2/model.safetensors")
    logits_parser.add_argument("--config", default="gpt2/config.json")
    logits_parser.add_argument("--tokens", required=True)

    generate_parser = subparsers.add_parser("generate")
    generate_parser.add_argument("--model", default="gpt2/model.safetensors")
    generate_parser.add_argument("--config", default="gpt2/config.json")
    generate_parser.add_argument("--tokens", required=True)
    generate_parser.add_argument("--tokensconfig", default="gpt2/tokens.json")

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

            logits_command(load_tensors(Path(args.model)), args.config, parse_tokens(args.tokens))

        case "generate":
            from inference_engine.commands import generate_command

            generate_command(
                load_tensors(Path(args.model)),
                args.config,
                parse_tokens(args.tokens),
                args.tokensconfig,
            )


if __name__ == "__main__":
    main()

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

    args = parser.parse_args()

    match args.command:
        case "inspect":
            from inference_engine.commands import inspect_command

            inspect_command(load_tensors(Path(args.path)))

        case "embed":
            from inference_engine.commands import embed_command

            embed_command(load_tensors(Path(args.path)), parse_tokens(args.tokens))


if __name__ == "__main__":
    main()

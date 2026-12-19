"""Entry point: translate natural-language prompts into function calls."""

import argparse
import sys

from llm_sdk import Small_LLM_Model
from src.engine import process_prompt
from src.models import (
    FunctionCall,
    InputFileError,
    OutputFileError,
    load_functions,
    load_prompts,
    write_function_calls,
)
from src.number_decoder import find_numeric_token_ids
from src.string_decoder import find_string_token_ids
from src.vocab import load_id_to_bytes, load_id_to_token

DEFAULT_FUNCTIONS = "data/input/functions_definition.json"
DEFAULT_INPUT = "data/input/function_calling_tests.json"
DEFAULT_OUTPUT = "data/output/function_calls.json"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse the command-line options."""
    parser = argparse.ArgumentParser(
        prog="python -m src",
        description="Translate prompts into function calls using "
        "constrained decoding.",
    )
    parser.add_argument(
        "--functions_definition",
        default=DEFAULT_FUNCTIONS,
        help=f"functions definition file (default: {DEFAULT_FUNCTIONS})",
    )
    parser.add_argument(
        "--input",
        default=DEFAULT_INPUT,
        help=f"prompts file (default: {DEFAULT_INPUT})",
    )
    parser.add_argument(
        "--output",
        default=DEFAULT_OUTPUT,
        help=f"output file (default: {DEFAULT_OUTPUT})",
    )
    return parser.parse_args(argv)


def run(args: argparse.Namespace) -> int:
    """Run the whole pipeline and return the exit code."""
    try:
        functions = load_functions(args.functions_definition)
        prompts = load_prompts(args.input)
    except InputFileError as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    if not functions:
        print("Error: no functions defined", file=sys.stderr)
        return 1

    try:
        write_function_calls(args.output, [])
    except OutputFileError as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1

    try:
        model = Small_LLM_Model()
        id_to_token = load_id_to_token(model.get_path_to_vocab_file())
        id_to_bytes = load_id_to_bytes(model.get_path_to_vocab_file())
    except Exception as error:  # the SDK can fail in many ways
        print(f"Error: cannot load the model: {error}", file=sys.stderr)
        return 1
    numeric_ids = find_numeric_token_ids(id_to_token)
    string_ids = find_string_token_ids(id_to_bytes)

    calls: list[FunctionCall] = []
    skipped = 0
    for index, item in enumerate(prompts, start=1):
        print(f"[{index}/{len(prompts)}] {item.prompt}")
        if not item.prompt.strip():
            skipped += 1
            print("  skipped: empty prompt", file=sys.stderr)
            continue
        try:
            calls.append(
                process_prompt(
                    model,
                    id_to_token,
                    id_to_bytes,
                    numeric_ids,
                    string_ids,
                    functions,
                    item.prompt,
                )
            )
        except Exception as error:  # one bad prompt must not stop the run
            skipped += 1
            print(f"  skipped: {error}", file=sys.stderr)

    try:
        write_function_calls(args.output, calls)
    except OutputFileError as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    print(f"Wrote {len(calls)} calls to {args.output} ({skipped} skipped)")
    return 0


def main() -> None:
    """Parse arguments, run, and exit with the right code."""
    args = parse_args()
    try:
        code = run(args)
    except KeyboardInterrupt:
        print("Interrupted", file=sys.stderr)
        code = 130
    except Exception as error:
        print(f"Error: {error}", file=sys.stderr)
        code = 1
    sys.exit(code)


if __name__ == "__main__":
    main()

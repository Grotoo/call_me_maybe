"""The function calling pipeline: choose a function, then fill arguments."""

import numpy as np
import numpy.typing as npt

from llm_sdk import Small_LLM_Model
from collections.abc import Sequence
from src.models import FunctionCall, FunctionDefinition
from src.number_decoder import generate_number_text
from src.option_decoder import choose_option
from src.string_decoder import generate_string_candidates
from src.validators import (
    is_regex_name,
    regex_matches_source,
    restore_prompt_case,
)


THINK_OFF = "<think>\n\n</think>\n\n"
PY_TYPES = {
    "number": "float",
    "integer": "int",
    "string": "str",
    "boolean": "bool",
}


def chat_prompt(
    user_text: str,
    assistant_start: str = "",
    examples: Sequence[tuple[str, str]] = (),
) -> str:
    """Wrap text in the chat format the model was trained on."""
    history = "".join(
        f"<|im_start|>user\n{request}<|im_end|>\n"
        f"<|im_start|>assistant\n{answer}<|im_end|>\n"
        for request, answer in examples
    )
    return (
        history
        + "<|im_start|>user\n" + user_text + "<|im_end|>\n"
        "<|im_start|>assistant\n" + THINK_OFF + assistant_start
    )


def build_prompt(user_prompt: str, functions: list[FunctionDefinition]) -> str:
    """Build the prompt that asks the model to choose a function."""
    lines = [f"- {fn.name}: {fn.description}" for fn in functions]
    return chat_prompt(
        "Choose the function that best fits the request.\n\n"
        "Available functions:\n" + "\n".join(lines) + "\n\n"
        f"Request: {user_prompt}\n\n"
        "Answer with the function name only."
    )


def select_function_name(
    model: Small_LLM_Model,
    id_to_token: dict[int, str],
    names: list[str],
    prompt: str,
) -> str:
    """Let the model choose one of the real function names."""
    ids: list[int] = model.encode(prompt)[0].tolist()
    return choose_option(model, id_to_token, names, ids)


def format_code_value(value: float | str | bool) -> str:
    """Write a value as Python source (strings are raw strings)."""
    if isinstance(value, bool):
        return "True" if value else "False"
    if isinstance(value, str):
        return f'r"{value}"'
    return str(value)


def build_code_prompt(
    user_prompt: str,
    fn: FunctionDefinition,
    values: dict[str, float | str | bool],
) -> str:
    """Build a Python-call prompt that the model continues."""
    signature = ", ".join(
        f"{name}: {PY_TYPES.get(spec.type, 'str')}"
        for name, spec in fn.parameters.items()
    )
    done = "".join(
        f"{name}={format_code_value(value)}, "
        for name, value in values.items()
    )
    return_type = PY_TYPES.get(fn.returns.type, "str")
    return (
        "import re\n\n"
        f"def {fn.name}({signature}) -> {return_type}:\n"
        f'    """{fn.description}"""\n\n'
        f"# Request: {user_prompt}\n"
        f"result = {fn.name}({done}"
    )


def fill_parameters(
    model: Small_LLM_Model,
    id_to_token: dict[int, str],
    id_to_bytes: dict[int, bytes],
    numeric_ids: list[int],
    string_ids: npt.NDArray[np.int64],
    user_prompt: str,
    fn: FunctionDefinition,
) -> dict[str, float | str | bool]:
    """Generate a value for each parameter of a function."""
    values: dict[str, float | str | bool] = {}
    for param, spec in fn.parameters.items():
        base = build_code_prompt(user_prompt, fn, values)
        if spec.type in ("number", "integer"):
            is_int = spec.type == "integer"
            ids: list[int] = model.encode(base + f"{param}=")[0].tolist()
            text = generate_number_text(
                model, id_to_token, numeric_ids, ids, integer=is_int
            )
            values[param] = int(text) if is_int else float(text)
        elif spec.type == "string":
            ids = model.encode(base + f'{param}=r"')[0].tolist()
            candidates = generate_string_candidates(
                model, id_to_bytes, string_ids, ids
            )
            earlier = [v for v in values.values() if isinstance(v, str)]
            if is_regex_name(param) and earlier:
                valid = [
                    c for c in candidates
                    if any(regex_matches_source(c[0], s) for s in earlier)
                ]
                candidates = valid or candidates
            text = max(candidates, key=lambda c: c[1])[0]
            values[param] = restore_prompt_case(text, user_prompt)
        elif spec.type == "boolean":
            ids = model.encode(base + f"{param}=")[0].tolist()
            choice = choose_option(
                model, id_to_token, ["True", "False"], ids
            )
            values[param] = choice == "True"
        else:
            raise NotImplementedError(f"Unsupported type: {spec.type}")
    return values


def process_prompt(
    model: Small_LLM_Model,
    id_to_token: dict[int, str],
    id_to_bytes: dict[int, bytes],
    numeric_ids: list[int],
    string_ids: npt.NDArray[np.int64],
    functions: list[FunctionDefinition],
    user_prompt: str,
) -> FunctionCall:
    """Turn one natural-language prompt into a function call."""
    names = [fn.name for fn in functions]
    name = select_function_name(
        model, id_to_token, names, build_prompt(user_prompt, functions)
    )
    fn = next(fn for fn in functions if fn.name == name)
    parameters = fill_parameters(
        model,
        id_to_token,
        id_to_bytes,
        numeric_ids,
        string_ids,
        user_prompt,
        fn,
    )
    return FunctionCall(prompt=user_prompt, name=name, parameters=parameters)

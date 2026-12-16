"""The function calling pipeline: choose a function, then fill arguments."""

import numpy as np
import numpy.typing as npt

from llm_sdk import Small_LLM_Model
from src.models import FunctionCall, FunctionDefinition
from src.number_decoder import generate_number_text
from src.string_decoder import generate_string_text


THINK_OFF = "<think>\n\n</think>\n\n"


def chat_prompt(user_text: str, assistant_start: str = "") -> str:
    """Wrap text in the chat format the model was trained on.

    The empty think block switches off the model's reasoning mode, so
    the answer starts right away.
    """
    return (
        "<|im_start|>user\n" + user_text + "<|im_end|>\n"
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
    """Generate a function name, allowing only real names to be built.

    Only tokens whose text appears inside some function name can ever be
    valid, so only those are checked. The model is asked only when there
    is a real choice between several tokens.
    """
    candidates = [
        (token_id, text)
        for token_id, text in id_to_token.items()
        if text and any(text in name for name in names)
    ]
    ids: list[int] = model.encode(prompt)[0].tolist()
    generated = ""
    while True:
        matching = [name for name in names if name.startswith(generated)]
        if len(matching) == 1:
            return matching[0]
        if generated in names:
            return generated
        allowed = [
            token_id
            for token_id, text in candidates
            if any(name.startswith(generated + text) for name in names)
        ]
        if not allowed:
            raise RuntimeError("No valid token to continue the name")
        if len(allowed) == 1:
            best = allowed[0]
        else:
            logits = model.get_logits_from_input_ids(ids)
            best = max(allowed, key=lambda token_id: logits[token_id])
        ids.append(best)
        generated += id_to_token[best]


def format_value(value: float | str) -> str:
    """Write a value the way it appears in the prompt."""
    return f'"{value}"' if isinstance(value, str) else str(value)


def build_args_prompt(
    user_prompt: str,
    fn: FunctionDefinition,
    values: dict[str, float | str | bool],
) -> str:
    """Build the prompt for extracting a function's arguments."""
    params = ", ".join(f"{n} ({p.type})" for n, p in fn.parameters.items())
    done = "".join(f"{n} = {format_value(v)}\n" for n, v in values.items())
    return chat_prompt(
        "Extract the arguments of a function call from the request.\n"
        "Rules:\n"
        "- Copy literal values from the request exactly.\n"
        "- A regex parameter is a regular expression pattern that matches "
        "the described text, not the text itself. Building blocks: "
        "\\d digit, \\w word character, \\s whitespace, [abc] any of "
        "a, b or c, + one or more.\n"
        "- A replacement parameter is the exact text to insert, for "
        "example the symbol itself when a symbol is described.\n"
        "- Example: 'Replace every space in a b c with an underscore' "
        'gives regex = "\\s" and replacement = "_".\n\n'
        f"Function: {fn.name}\n"
        f"Description: {fn.description}\n"
        f"Parameters: {params}\n"
        f"Request: {user_prompt}\n\n"
        "Write one line per parameter as: name = value. "
        "Write text values in double quotes.",
        done,
    )


def fill_parameters(
    model: Small_LLM_Model,
    id_to_token: dict[int, str],
    numeric_ids: list[int],
    string_ids: npt.NDArray[np.int64],
    user_prompt: str,
    fn: FunctionDefinition,
) -> dict[str, float | str | bool]:
    """Generate a value for each parameter of a function."""
    values: dict[str, float | str | bool] = {}
    for param, spec in fn.parameters.items():
        base = build_args_prompt(user_prompt, fn, values)
        if spec.type == "number":
            ids: list[int] = model.encode(base + f"{param} =")[0].tolist()
            text = generate_number_text(model, id_to_token, numeric_ids, ids)
            values[param] = float(text)
        elif spec.type == "string":
            ids = model.encode(base + f'{param} = "')[0].tolist()
            values[param] = generate_string_text(
                model, id_to_token, string_ids, ids
            )
        else:
            raise NotImplementedError(f"Unsupported type: {spec.type}")
    return values


def process_prompt(
    model: Small_LLM_Model,
    id_to_token: dict[int, str],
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
        model, id_to_token, numeric_ids, string_ids, user_prompt, fn
    )
    return FunctionCall(prompt=user_prompt, name=name, parameters=parameters)
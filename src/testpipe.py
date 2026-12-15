import json

import numpy as np

from llm_sdk import Small_LLM_Model
from src.models import FunctionDefinition, load_functions
from src.number_decoder import find_numeric_token_ids, generate_number_text
from src.string_decoder import find_string_token_ids, generate_string_text
from src.vocab import load_id_to_token


def build_prompt(user_prompt: str, functions: list[FunctionDefinition]) -> str:
    """Build the prompt that asks the model to choose a function."""
    lines = [f"- {fn.name}: {fn.description}" for fn in functions]
    return (
        "You choose which function best fits a request.\n\n"
        "Available functions:\n" + "\n".join(lines) + "\n\n"
        f"Request: {user_prompt}\n"
        "Function name:\n"
    )


def select_function_name(
    model: Small_LLM_Model,
    id_to_token: dict[int, str],
    names: list[str],
    prompt: str,
) -> str:
    """Generate a function name, allowing only real names to be built."""
    ids: list[int] = model.encode(prompt)[0].tolist()
    generated = ""
    while generated not in names:
        logits = np.array(model.get_logits_from_input_ids(ids))
        mask = np.full(len(logits), -np.inf)
        for token_id, text in id_to_token.items():
            candidate = generated + text
            if text and any(name.startswith(candidate) for name in names):
                mask[token_id] = 0.0
        if not np.isfinite(mask).any():
            raise RuntimeError("No valid token to continue the name")
        next_id = int(np.argmax(logits + mask))
        ids.append(next_id)
        generated += id_to_token[next_id]
    return generated


def format_value(value: float | str) -> str:
    """Write a value the way it appears in the prompt."""
    return f'"{value}"' if isinstance(value, str) else str(value)


def build_args_prompt(
    user_prompt: str,
    fn: FunctionDefinition,
    values: dict[str, float | str],
) -> str:
    """Build the prompt for extracting a function's arguments."""
    params = ", ".join(f"{n} ({p.type})" for n, p in fn.parameters.items())
    done = "".join(f"{n} = {format_value(v)}\n" for n, v in values.items())
    return (
        "Extract the arguments of a function call from the request.\n\n"
        f"Function: {fn.name}\n"
        f"Description: {fn.description}\n"
        f"Parameters: {params}\n"
        f"Request: {user_prompt}\n\n"
        "Arguments:\n" + done
    )


def fill_parameters(
    model: Small_LLM_Model,
    id_to_token: dict[int, str],
    numeric_ids: list[int],
    string_ids: np.ndarray,
    user_prompt: str,
    fn: FunctionDefinition,
) -> dict[str, float | str]:
    """Generate a value for each parameter of a function."""
    values: dict[str, float | str] = {}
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


model = Small_LLM_Model()
id_to_token = load_id_to_token(model.get_path_to_vocab_file())
numeric_ids = find_numeric_token_ids(id_to_token)
string_ids = find_string_token_ids(id_to_token)
functions = load_functions("data/input/functions_definition.json")
names = [fn.name for fn in functions]
by_name = {fn.name: fn for fn in functions}
print("numeric tokens:", len(numeric_ids), "string tokens:", len(string_ids))

tests = [
    "What is the sum of 2 and 3?",
    "Add -4.5 and 10",
    "Greet shrek",
    "Greet john",
    "Reverse the string 'hello'",
    "Replace all numbers in \"Hello 34 I'm 233 years old\" with NUMBERS",
]
for test in tests:
    name = select_function_name(
        model, id_to_token, names, build_prompt(test, functions)
    )
    try:
        params = fill_parameters(
            model, id_to_token, numeric_ids, string_ids, test,
            by_name[name],
        )
    except (NotImplementedError, ValueError) as error:
        print(test, "->", name, "ERROR:", error)
        continue
    print(json.dumps({"prompt": test, "name": name, "parameters": params}))
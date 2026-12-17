"""Constrained decoding of number values."""

import re

import numpy as np

from llm_sdk import Small_LLM_Model

NUMBER_CHARS = set("-.0123456789")
MAX_NUMBER_CHARS = 25
_PREFIX = re.compile(r"^ ?-?(\d+(\.\d*)?)?$")
_COMPLETE = re.compile(r"^ ?-?\d+(\.\d+)?$")
_INT_PREFIX = re.compile(r"^ ?-?\d*$")
_INT_COMPLETE = re.compile(r"^ ?-?\d+$")


def find_numeric_token_ids(id_to_token: dict[int, str]) -> list[int]:
    """Find all tokens made only of digits, '-' and '.'.

    A single leading space is allowed, because the tokenizer joins a
    space and a minus sign into one token.

    Args:
        id_to_token: Mapping from token ID to token text.

    Returns:
        The IDs of the tokens that could be part of a number.
    """
    return [
        token_id
        for token_id, text in id_to_token.items()
        if text and set(text.lstrip(" ")) <= NUMBER_CHARS
    ]


def generate_number_text(
    model: Small_LLM_Model,
    id_to_token: dict[int, str],
    numeric_ids: list[int],
    ids: list[int],
    integer: bool = False,
) -> str:
    """Let the model write a number, allowing only valid number tokens.

    At each step only tokens that keep the text a valid number prefix
    are allowed. Once the text is a complete number, generation stops
    if the model's own favourite token is not a number token.

    Args:
        model: The language model.
        id_to_token: Mapping from token ID to token text.
        numeric_ids: Candidate token IDs from find_numeric_token_ids.
        ids: Token IDs of the prompt, ending right before the value.
        integer: If True, no decimal point is allowed.

    Returns:
        The number as text, for example "-12.5".

    Raises:
        ValueError: If no valid number could be produced.
    """
    prefix = _INT_PREFIX if integer else _PREFIX
    complete = _INT_COMPLETE if integer else _COMPLETE
    ids = list(ids)
    text = ""
    while len(text) < MAX_NUMBER_CHARS:
        logits = np.array(model.get_logits_from_input_ids(ids))
        allowed = [
            token_id
            for token_id in numeric_ids
            if prefix.match(text + id_to_token[token_id])
        ]
        if not allowed:
            break
        if complete.match(text) and int(np.argmax(logits)) not in allowed:
            break
        best = max(allowed, key=lambda token_id: logits[token_id])
        ids.append(best)
        text += id_to_token[best]

    text = text.rstrip(".")
    if not complete.match(text):
        raise ValueError(f"Model did not produce a valid number: {text!r}")
    return text.strip()

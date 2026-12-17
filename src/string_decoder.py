"""Constrained decoding of string values."""

import numpy as np
import numpy.typing as npt

from llm_sdk import Small_LLM_Model

MAX_STRING_CHARS = 200


def is_plain_text(text: str) -> bool:
    """Tell whether a token is printable ASCII without a double quote."""
    return bool(text) and all(
        " " <= char <= "~" and char != '"' for char in text
    )


def find_string_token_ids(
    id_to_token: dict[int, str],
) -> npt.NDArray[np.int64]:
    """Find all tokens that can be written inside a string value.

    Args:
        id_to_token: Mapping from token ID to token text.

    Returns:
        The IDs of tokens made only of printable ASCII, no double quote.
    """
    return np.array(
        [
            token_id
            for token_id, text in id_to_token.items()
            if is_plain_text(text)
        ],
        dtype=np.int64,
    )


def generate_string_text(
    model: Small_LLM_Model,
    id_to_token: dict[int, str],
    string_ids: npt.NDArray[np.int64],
    ids: list[int],
) -> str:
    """Let the model write a string value, token by token.

    The prompt must end right after the opening quote. Only plain
    tokens are allowed. Generation stops when the model's own favourite
    token is a closing quote, a newline or the end of text.

    Args:
        model: The language model.
        id_to_token: Mapping from token ID to token text.
        string_ids: Allowed token IDs from find_string_token_ids.
        ids: Token IDs of the prompt, ending after the opening quote.

    Returns:
        The raw string value, without the quotes.
    """
    ids = list(ids)
    text = ""
    while len(text) < MAX_STRING_CHARS:
        logits = np.array(model.get_logits_from_input_ids(ids))
        top_text = id_to_token.get(int(np.argmax(logits)))
        if top_text is None or top_text.startswith(('"', "\n")):
            break
        mask = np.full(len(logits), -np.inf)
        mask[string_ids] = 0.0
        best = int(np.argmax(logits + mask))
        ids.append(best)
        text += id_to_token[best]
    return text

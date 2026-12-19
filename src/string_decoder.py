"""Constrained decoding of string values."""

import numpy as np
import numpy.typing as npt

from llm_sdk import Small_LLM_Model

MAX_STRING_BYTES = 400
FORBIDDEN_BYTES = set(range(32)) | {34, 127}


def find_string_token_ids(
    id_to_bytes: dict[int, bytes],
) -> npt.NDArray[np.int64]:
    """Find all tokens that can be written inside a string value.

    A token is allowed if it has no control character and no double
    quote. Non-ASCII bytes are allowed.

    Args:
        id_to_bytes: Mapping from token ID to the token's bytes.

    Returns:
        The IDs of the allowed tokens.
    """
    return np.array(
        [
            token_id
            for token_id, data in id_to_bytes.items()
            if data and not FORBIDDEN_BYTES.intersection(data)
        ],
        dtype=np.int64,
    )


def _stop_position(token: bytes) -> int | None:
    """Return where a token ends the string (quote or newline), if any."""
    stops = [i for i in (token.find(b'"'), token.find(b"\n")) if i != -1]
    return min(stops) if stops else None


def _log_z(logits: npt.NDArray[np.float64]) -> float:
    """Log of the sum of exp over the whole vocabulary."""
    peak = float(np.max(logits))
    return peak + float(np.log(np.sum(np.exp(logits - peak))))


def _complete(
    model: Small_LLM_Model,
    id_to_bytes: dict[int, bytes],
    string_ids: npt.NDArray[np.int64],
    ids: list[int],
    data: bytes = b"",
    total: float = 0.0,
    count: int = 0,
) -> tuple[str, float]:
    """Finish a string greedily and score it.

    The score is the mean log-probability (over the full vocabulary)
    of every token, including the first forced one (passed in as
    total/count) and the closing quote.

    Returns:
        The string and its mean log-probability per token.
    """
    ids = list(ids)
    while len(data) < MAX_STRING_BYTES:
        logits = np.array(model.get_logits_from_input_ids(ids))
        log_z = _log_z(logits)
        favourite = int(np.argmax(logits))
        top = id_to_bytes.get(favourite)
        if top is None:
            break
        cut = _stop_position(top)
        if cut is not None:
            data += top[:cut]
            total += float(logits[favourite]) - log_z
            count += 1
            break
        best = int(string_ids[int(np.argmax(logits[string_ids]))])
        total += float(logits[best]) - log_z
        count += 1
        ids.append(best)
        data += id_to_bytes[best]
    return data.decode("utf-8", errors="ignore"), total / max(count, 1)


def generate_string_text(
    model: Small_LLM_Model,
    id_to_bytes: dict[int, bytes],
    string_ids: npt.NDArray[np.int64],
    ids: list[int],
) -> str:
    """Let the model write a string value, token by token.

    The prompt must end right after the opening quote.

    Returns:
        The raw string value, without the quotes.
    """
    return _complete(model, id_to_bytes, string_ids, ids)[0]


def generate_string_candidates(
    model: Small_LLM_Model,
    id_to_bytes: dict[int, bytes],
    string_ids: npt.NDArray[np.int64],
    ids: list[int],
    k: int = 3,
) -> list[tuple[str, float]]:
    """Write up to k candidate strings, one per likely first token.

    If the model's favourite first token already closes the string
    (an empty value), only that single result is returned.

    Returns:
        A list of (text, mean log-probability) pairs.
    """
    logits = np.array(model.get_logits_from_input_ids(list(ids)))
    top = id_to_bytes.get(int(np.argmax(logits)))
    if top is None or _stop_position(top) is not None:
        return [_complete(model, id_to_bytes, string_ids, ids)]
    log_z = _log_z(logits)
    order = np.argsort(logits[string_ids])[::-1][:k]
    candidates: list[tuple[str, float]] = []
    for position in order:
        first = int(string_ids[position])
        candidates.append(
            _complete(
                model,
                id_to_bytes,
                string_ids,
                list(ids) + [first],
                id_to_bytes[first],
                float(logits[first]) - log_z,
                1,
            )
        )
    return candidates

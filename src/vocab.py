"""Vocabulary helpers: map token IDs to the text they stand for."""

import json


def load_id_to_token(path: str) -> dict[int, str]:
    """Load the vocab file and invert it to token ID -> text.

    Byte-level BPE markers are converted: 'Ġ' is a space and 'Ċ' a
    newline.

    Args:
        path: Path to the vocabulary JSON file (token -> ID).

    Returns:
        A dict mapping each token ID to its text.

    Raises:
        RuntimeError: If the file cannot be read or parsed.
    """
    try:
        with open(path, "r", encoding="utf-8") as file:
            vocab = json.load(file)
    except (OSError, ValueError) as error:
        raise RuntimeError(f"Cannot load vocab {path}: {error}") from None

    return {
        token_id: token.replace("Ġ", " ").replace("Ċ", "\n")
        for token, token_id in vocab.items()
    }

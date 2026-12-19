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


def _byte_decoder() -> dict[str, int]:
    """Map the stand-in characters of byte-level BPE back to bytes."""
    byte_values = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    chars = list(byte_values)
    extra = 0
    for byte in range(256):
        if byte not in byte_values:
            byte_values.append(byte)
            chars.append(256 + extra)
            extra += 1
    return {chr(char): byte for byte, char in zip(byte_values, chars)}


def load_id_to_bytes(path: str) -> dict[int, bytes]:
    """Load the vocab file as token ID -> the real bytes of the token.

    Args:
        path: Path to the vocabulary JSON file (token -> ID).

    Returns:
        A dict mapping each token ID to its bytes. Tokens that cannot
        be converted are left out.

    Raises:
        RuntimeError: If the file cannot be read or parsed.
    """
    try:
        with open(path, "r", encoding="utf-8") as file:
            vocab = json.load(file)
    except (OSError, ValueError) as error:
        raise RuntimeError(f"Cannot load vocab {path}: {error}") from None

    decoder = _byte_decoder()
    result: dict[int, bytes] = {}
    for token, token_id in vocab.items():
        try:
            result[token_id] = bytes(decoder[char] for char in token)
        except KeyError:
            continue
    return result

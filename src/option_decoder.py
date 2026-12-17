"""Constrained choice between a fixed set of text options."""

from llm_sdk import Small_LLM_Model


def choose_option(
    model: Small_LLM_Model,
    id_to_token: dict[int, str],
    options: list[str],
    ids: list[int],
) -> str:
    """Let the model pick one of several fixed text options.

    Only tokens that keep the text a prefix of some option are allowed.
    The model is asked only when there is a real choice, and generation
    ends as soon as only one option is left.

    Args:
        model: The language model.
        id_to_token: Mapping from token ID to token text.
        options: The allowed final texts.
        ids: Token IDs of the prompt, ending right before the answer.

    Returns:
        The chosen option, exactly as written in options.

    Raises:
        RuntimeError: If no token can continue any option.
    """
    ids = list(ids)
    candidates = [
        (token_id, text)
        for token_id, text in id_to_token.items()
        if text and any(text in option for option in options)
    ]
    generated = ""
    while True:
        matching = [o for o in options if o.startswith(generated)]
        if len(matching) == 1:
            return matching[0]
        if generated in options:
            return generated
        allowed = [
            token_id
            for token_id, text in candidates
            if any(o.startswith(generated + text) for o in options)
        ]
        if not allowed:
            raise RuntimeError("No valid token to continue the answer")
        if len(allowed) == 1:
            best = allowed[0]
        else:
            logits = model.get_logits_from_input_ids(ids)
            best = max(allowed, key=lambda token_id: logits[token_id])
        ids.append(best)
        generated += id_to_token[best]

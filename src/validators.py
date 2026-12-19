"""Cheap checks that reject unusable argument candidates."""

import re

REGEX_HINTS = ("regex", "regexp", "pattern")


def is_regex_name(name: str) -> bool:
    """Return True if a parameter name suggests a regular expression."""
    lowered = name.lower()
    return any(hint in lowered for hint in REGEX_HINTS)


def regex_matches_source(pattern: str, source: str) -> bool:
    """Return True if the pattern compiles and matches inside source."""
    if not pattern:
        return False
    try:
        return re.search(pattern, source) is not None
    except re.error:
        return False


def restore_prompt_case(value: str, prompt: str) -> str:
    """Return the prompt's own spelling if value differs only by case."""
    if not value or value in prompt:
        return value
    index = prompt.lower().find(value.lower())
    if index == -1:
        return value
    return prompt[index:index + len(value)]

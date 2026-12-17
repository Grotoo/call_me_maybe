"""Pydantic models and file helpers for the project's input and output."""

import json
import os
from typing import Any

from pydantic import BaseModel, ValidationError


class InputFileError(Exception):
    """Raised when an input file is missing, unreadable or invalid."""


class OutputFileError(Exception):
    """Raised when the output file cannot be written."""


class ParameterSpec(BaseModel):
    """Type description of a parameter or return value."""

    type: str


class FunctionDefinition(BaseModel):
    """One callable function from functions_definition.json."""

    name: str
    description: str
    parameters: dict[str, ParameterSpec]
    returns: ParameterSpec


class PromptItem(BaseModel):
    """One natural-language request from the tests file."""

    prompt: str


class FunctionCall(BaseModel):
    """One result: exactly the three keys the subject asks for."""

    prompt: str
    name: str
    parameters: dict[str, int | float | str | bool]


def _read_json_array(path: str) -> list[Any]:
    """Read a JSON file that must contain an array.

    Raises:
        InputFileError: If the file is missing, unreadable, not valid
            JSON, or does not contain an array.
    """
    try:
        with open(path, "r", encoding="utf-8") as file:
            raw = json.load(file)
    except FileNotFoundError:
        raise InputFileError(f"File not found: {path}") from None
    except json.JSONDecodeError as error:
        raise InputFileError(f"Invalid JSON in {path}: {error}") from None
    except (OSError, UnicodeDecodeError) as error:
        raise InputFileError(f"Cannot read {path}: {error}") from None

    if not isinstance(raw, list):
        raise InputFileError(f"{path} must contain a JSON array")
    return raw


def load_functions(path: str) -> list[FunctionDefinition]:
    """Load and validate the function definitions file."""
    raw = _read_json_array(path)
    try:
        return [FunctionDefinition.model_validate(item) for item in raw]
    except ValidationError as error:
        raise InputFileError(f"Invalid content in {path}: {error}") from None


def load_prompts(path: str) -> list[PromptItem]:
    """Load and validate the prompts file."""
    raw = _read_json_array(path)
    try:
        return [PromptItem.model_validate(item) for item in raw]
    except ValidationError as error:
        raise InputFileError(f"Invalid content in {path}: {error}") from None


def write_function_calls(path: str, calls: list[FunctionCall]) -> None:
    """Write the results as a JSON array, creating folders if needed.

    Raises:
        OutputFileError: If the file cannot be written.
    """
    try:
        directory = os.path.dirname(path)
        if directory:
            os.makedirs(directory, exist_ok=True)
        with open(path, "w", encoding="utf-8") as file:
            json.dump(
                [call.model_dump() for call in calls],
                file,
                indent=2,
                ensure_ascii=False,
            )
            file.write("\n")
    except OSError as error:
        raise OutputFileError(f"Cannot write {path}: {error}") from None

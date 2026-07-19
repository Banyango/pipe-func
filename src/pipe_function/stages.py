"""Stage types and the literal parsing that builds them.

A stage is one step in a pipe: either an object literal supplying initial data,
or a named call. The helpers here turn segment text into those types.

This module has no internal dependencies.
"""

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple, Union

_QUOTES = ("'", '"')


@dataclass(frozen=True)
class Literal:
    """An object literal supplying a pipe's initial data, e.g. ``{a:1, b:2}``."""

    value: Dict[str, Any]


@dataclass(frozen=True)
class Call:
    """A stage invocation, e.g. ``format`` or ``format {type:desc}``."""

    name: str
    options: Optional[Dict[str, Any]] = None


Stage = Union[Literal, Call]


def parse_value(text: str) -> Any:
    """Parse a single unquoted literal value from a pipe expression."""
    text = text.strip()
    lowered = text.lower()
    if lowered == "true":
        return True
    if lowered == "false":
        return False
    if lowered in ("none", "null"):
        return None
    if len(text) >= 2 and text[0] == text[-1] and text[0] in _QUOTES:
        return text[1:-1]
    try:
        return int(text)
    except ValueError:
        pass
    try:
        return float(text)
    except ValueError:
        return text


def split_pairs(inner: str) -> List[str]:
    """Split an object literal's body on top-level commas.

    Commas inside nested braces or quotes belong to a value, not to the pair
    list, so ``{tags:{a,b}}`` and ``{name:'Tim, Jr'}`` stay in one piece.
    """
    parts: List[str] = []
    buf: List[str] = []
    depth = 0
    quote: Optional[str] = None

    for char in inner:
        if quote:
            buf.append(char)
            if char == quote:
                quote = None
            continue
        if char in _QUOTES:
            quote = char
            buf.append(char)
            continue
        if char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
        elif char == "," and depth == 0:
            parts.append("".join(buf))
            buf = []
            continue
        buf.append(char)

    parts.append("".join(buf))
    return parts


def parse_object_literal(text: str) -> Dict[str, Any]:
    """Parse a `{key:value, key2:value2}` literal into a dict.

    Keys and values are unquoted bare tokens (e.g. `{a:1, b:2}`); values are
    coerced to int/float/bool/None where possible, otherwise left as strings.
    """
    text = text.strip()
    if not (text.startswith("{") and text.endswith("}")):
        raise ValueError(
            f"Expected an object literal like '{{a:1, b:2}}', got: {text!r}"
        )
    inner = text[1:-1].strip()
    if not inner:
        return {}

    result: Dict[str, Any] = {}
    for part in split_pairs(inner):
        part = part.strip()
        if not part:
            continue
        if ":" not in part:
            raise ValueError(f"Expected 'key:value' pair, got: {part!r}")
        key, _, value = part.partition(":")
        result[key.strip()] = parse_value(value)
    return result


def parse_call_segment(segment: str) -> Tuple[str, Optional[Dict[str, Any]]]:
    """Parse a `name` or `name {opt:val}` pipe segment into (name, options)."""
    segment = segment.strip()
    brace_idx = segment.find("{")
    if brace_idx == -1:
        return segment, None
    name = segment[:brace_idx].strip()
    options = parse_object_literal(segment[brace_idx:])
    return name, options

"""Tokenizer for pipe expressions.

Splits a pipe string into the alternating ``segment``/``op`` token stream the
parser consumes. Injected into the parser so it can be tested on its own.

This module has no internal dependencies.
"""

from typing import List, Optional, Tuple

# Longest-first: '||' must be matched before '|', '&&' before a bare '&'.
_OPERATORS: Tuple[str, ...] = ("||", "&&", "|", ";")

_QUOTES = ("'", '"')


class Tokenizer:
    """Splits pipe expressions into alternating ``segment`` and ``op`` tokens."""

    def tokenize(self, text: str) -> List[Tuple[str, str]]:
        """Split a pipe string into alternating ``segment`` and ``op`` tokens.

        Operators are only recognized at the top level: inside ``{...}`` or a
        quoted string they're ordinary characters, so ``{name:a|b}`` is one
        segment rather than a broken pipe.
        """
        tokens: List[Tuple[str, str]] = []
        buf: List[str] = []
        depth = 0
        quote: Optional[str] = None
        index = 0
        length = len(text)

        while index < length:
            char = text[index]

            if quote:
                buf.append(char)
                if char == quote:
                    quote = None
                index += 1
                continue

            if char in _QUOTES:
                quote = char
                buf.append(char)
                index += 1
                continue

            if char == "{":
                depth += 1
                buf.append(char)
                index += 1
                continue

            if char == "}":
                depth -= 1
                if depth < 0:
                    raise ValueError(f"Unbalanced '}}' in pipe expression: {text!r}")
                buf.append(char)
                index += 1
                continue

            if depth == 0:
                operator = next(
                    (op for op in _OPERATORS if text.startswith(op, index)), None
                )
                if operator:
                    tokens.append(("segment", "".join(buf)))
                    tokens.append(("op", operator))
                    buf = []
                    index += len(operator)
                    continue
                if char == "&":
                    raise ValueError(
                        "Background '&' is not supported; use ';' to run stages in "
                        "sequence, or '&&' to run the next stage only if this one "
                        "succeeds"
                    )

            buf.append(char)
            index += 1

        if quote:
            raise ValueError(
                f"Unterminated {quote} string in pipe expression: {text!r}"
            )
        if depth:
            raise ValueError(f"Unbalanced '{{' in pipe expression: {text!r}")

        tokens.append(("segment", "".join(buf)))
        return tokens

"""Parser for pipe expressions.

Turns a pipe string into an AST. The grammar mirrors a Unix shell's, with the
same precedence: ``|`` binds tightest, then ``&&``/``||`` (equal precedence,
left-associative), then ``;`` loosest.

    sequence := and_or ( ';' and_or )*
    and_or   := pipe ( ('&&' | '||') pipe )*
    pipe     := stage ( '|' stage )*
    stage    := object_literal | name [ object_literal ]

Two places where the shell analogy deliberately stops:

* A ``|`` chain fails as a unit. In a shell, ``a | b | c`` still runs ``c`` when
  ``b`` fails — ``c`` just reads short stdin. Here a failed stage produces no
  model to hand downstream, so the chain can't continue. Pipes are implicitly
  ``pipefail`` and there is no option to make them otherwise.
* There is no ``&``. Backgrounding needs a thread pool and stages are plain sync
  functions over a module-global registry, so it's rejected with a clear error
  rather than parsed into a node nothing can execute.

Tokenizing lives in ``tokenizer``, the node types in ``nodes``, and the stage
types in ``stages``, so ``pipeline`` can import any of them without a cycle.
"""

from typing import List, Optional, Tuple

from pipe_function.nodes import AndOperator, Node, OrOperator, Pipe, SequenceOperator
from pipe_function.stages import Call, Literal, Stage, parse_call_segment, parse_object_literal
from pipe_function.tokenizer import Tokenizer


class Parser:
    """Precedence-climbing parser over the alternating token stream."""

    def __init__(self, tokenizer: Tokenizer) -> None:
        self._tokenizer = tokenizer
        self._tokens: List[Tuple[str, str]] = []
        self._source = ""
        self._pos = 0

    def parse(self, pipe_str: str) -> Node:
        """Parse a pipe expression into an AST.

        Raises:
            ValueError: if the expression is empty or malformed (an unbalanced
                brace, an unterminated string, a missing or empty stage, or a
                background ``&``).
        """
        if not pipe_str.strip():
            raise ValueError("Pipe expression must not be empty")

        self._tokens = self._tokenizer.tokenize(pipe_str)
        self._source = pipe_str
        self._pos = 0

        node = self._parse_sequence()
        if self._pos != len(self._tokens):
            raise ValueError(f"Trailing input in pipe expression: {self._source!r}")
        return node

    def peek_operator(self) -> Optional[str]:
        if self._pos < len(self._tokens) and self._tokens[self._pos][0] == "op":
            return self._tokens[self._pos][1]
        return None

    def _at_trailing_blank(self) -> bool:
        """True when only a blank final segment remains (a trailing ';')."""
        return (
            self._pos == len(self._tokens) - 1
            and self._tokens[self._pos][0] == "segment"
            and not self._tokens[self._pos][1].strip()
        )

    def _parse_sequence(self) -> Node:
        nodes = [self._parse_and_or()]
        while self.peek_operator() == ";":
            self._pos += 1
            # A shell tolerates a trailing ';'; `a ;` is just `a`.
            if self._at_trailing_blank():
                self._pos += 1
                break
            nodes.append(self._parse_and_or())
        return nodes[0] if len(nodes) == 1 else SequenceOperator(nodes)

    def _parse_and_or(self) -> Node:
        node: Node = self._parse_pipe()
        while True:
            operator = self.peek_operator()
            if operator not in ("&&", "||"):
                return node
            self._pos += 1
            # Left-associative: `a || b && c` is `(a || b) && c`.
            right = self._parse_pipe()
            node = AndOperator(node, right) if operator == "&&" else OrOperator(node, right)

    def _parse_pipe(self) -> Pipe:
        stages = [self._parse_stage()]
        while self.peek_operator() == "|":
            self._pos += 1
            stages.append(self._parse_stage())
        return Pipe(stages)

    def _parse_stage(self) -> Stage:
        if self._pos >= len(self._tokens) or self._tokens[self._pos][0] != "segment":
            raise ValueError(f"Expected a stage in pipe expression: {self._source!r}")
        text = self._tokens[self._pos][1].strip()
        self._pos += 1

        if not text:
            raise ValueError(f"Empty stage in pipe expression: {self._source!r}")
        if text.startswith("{"):
            return Literal(parse_object_literal(text))
        name, options = parse_call_segment(text)
        return Call(name, options)

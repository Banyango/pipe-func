"""AST node types for pipe expressions.

The nodes the parser builds, mirroring a shell's precedence: ``|`` binds
tightest, then ``&&``/``||``, then ``;`` loosest.

Depends only on ``stages``; nothing here imports the parser.
"""

from dataclasses import dataclass
from typing import List, Union

from pipe_function.stages import Stage


@dataclass(frozen=True)
class Pipe:
    """``a | b | c`` — stages chained by data flow. Fails as a unit."""

    stages: List[Stage]


@dataclass(frozen=True)
class AndOperator:
    """``a && b`` — run the right side only if the left side didn't raise."""

    left: "Node"
    right: "Node"


@dataclass(frozen=True)
class OrOperator:
    """``a || b`` — run the right side only if the left side raised."""

    left: "Node"
    right: "Node"


@dataclass(frozen=True)
class SequenceOperator:
    """``a ; b`` — run each in order regardless of whether the previous raised.

    The left side's failure is discarded the way a shell overwrites ``$?``; only
    the last node's value is returned.
    """

    nodes: List["Node"]


Node = Union[Pipe, AndOperator, OrOperator, SequenceOperator]

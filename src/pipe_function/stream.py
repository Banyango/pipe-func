"""Lazy typed streams for pipe-func.

A :class:`Stream` wraps an iterator of pydantic models and carries the concrete
element type alongside the data. Stages written generically over a ``TypeVar``
(``Stream[T] -> Stream[T]``) therefore stay type-aware at runtime: the element
type rides on the value, not just the annotation.

This module deliberately has no internal dependencies so that both
``pipeline`` and ``operators`` can import from it without a cycle.
"""

from typing import (
    Any,
    AsyncIterable,
    AsyncIterator,
    Generic,
    Iterable,
    Optional,
    TypeVar,
    Union,
    get_args,
    get_origin,
)

from pydantic import BaseModel

# Element type of a stream. Bound to BaseModel so streamed items stay typed.
T = TypeVar("T", bound=BaseModel)


async def _as_async(source: Iterable[T]) -> AsyncIterator[T]:
    """Adapt a plain sync iterable into an async iterator."""
    for item in source:
        yield item


class Stream(Generic[T]):
    """A lazy, typed sequence of pydantic models flowing through a pipe.

    The wrapped ``source`` is only consumed when the stream is iterated, so
    operators such as ``paginate`` and ``filter`` compose without materializing
    the data. ``element_type`` records the concrete model class of the items,
    which lets generic operators validate and coerce against real fields.

    Iteration is async-only (``async for``): a sync source is adapted so the
    pipeline and operators always consume streams the same way, whether the
    underlying source is a sync iterable or an ``async def`` generator.
    """

    def __init__(
        self,
        source: Union[Iterable[T], AsyncIterable[T]],
        element_type: type[T],
    ) -> None:
        if hasattr(source, "__aiter__"):
            self._ait: AsyncIterator[T] = source.__aiter__()
        else:
            self._ait = _as_async(source)
        self.element_type: type[T] = element_type

    def __aiter__(self) -> AsyncIterator[T]:
        return self._ait


def is_stream_annotation(annotation: Any) -> bool:
    """Return True if ``annotation`` is ``Stream`` or ``Stream[...]``."""
    return annotation is Stream or get_origin(annotation) is Stream


def stream_element_type(annotation: Any) -> Optional[type]:
    """Return the concrete element model of a ``Stream[...]`` annotation.

    Returns ``None`` when the stream is unparameterized or parameterized with a
    ``TypeVar`` (e.g. a generic ``Stream[T] -> Stream[T]`` operator); in that
    case the element type is only known at runtime from the incoming stream.
    """
    args = get_args(annotation)
    if args:
        candidate = args[0]
        if isinstance(candidate, type) and issubclass(candidate, BaseModel):
            return candidate
    return None

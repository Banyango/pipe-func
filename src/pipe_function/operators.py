"""Built-in generic stream operators.

These operate on any ``Stream`` regardless of element type — they are written
over the ``TypeVar`` ``T`` and read the concrete element type from the incoming
stream at runtime (``data.element_type``), which keeps them type-aware.

They are not auto-registered (importing this module has no side effects on the
global registry). Call :func:`register_stream_builtins` to add them to a
pipeline.
"""

from typing import Any, AsyncIterator, Dict

from pydantic import BaseModel, ConfigDict

from pipe_function.pipeline import Pipeline
from pipe_function.stream import Stream, T


class PaginateOptions(BaseModel):
    page: int = 1
    size: int = 20


def paginate(
    data: Stream[T], options: PaginateOptions = PaginateOptions()
) -> Stream[T]:
    """Lazily yield a single page of ``size`` items from the stream.

    ``page`` is 1-based. Items before the requested page are pulled and
    discarded (a generic stream has no random access), and iteration stops as
    soon as the page is filled — nothing past the page is consumed.
    """
    start = (options.page - 1) * options.size
    end = start + options.size

    # Items before `start` are pulled and discarded (a generic stream has no
    # random access); iteration stops as soon as the page is filled without
    # pulling the item just past it, so pagination stays maximally lazy.
    async def _agen() -> AsyncIterator[T]:
        idx = 0
        async for item in data:
            if start <= idx < end:
                yield item
            idx += 1
            if idx >= end:
                break

    return Stream(_agen(), data.element_type)


class FilterOptions(BaseModel):
    # Predicates are dynamic field==value pairs (e.g. `{name:Tim}`), so extra
    # keys are allowed and read back from ``model_extra``.
    model_config = ConfigDict(extra="allow")


def filter_stream(
    data: Stream[T], options: FilterOptions = FilterOptions()
) -> Stream[T]:
    """Lazily yield items whose fields match every ``field==value`` predicate.

    Predicate keys are validated against the stream's element type, so a typo
    or a field that doesn't exist raises rather than silently matching nothing.
    """
    predicates: Dict[str, Any] = dict(options.model_extra or {})
    element_type = data.element_type
    valid_fields = set(element_type.model_fields)
    unknown = [key for key in predicates if key not in valid_fields]
    if unknown:
        raise ValueError(
            f"filter: {unknown} not a field of {element_type.__name__} "
            f"(valid fields: {sorted(valid_fields)})"
        )

    async def _agen() -> AsyncIterator[T]:
        async for item in data:
            if all(getattr(item, key) == value for key, value in predicates.items()):
                yield item

    return Stream(_agen(), element_type)


def register_stream_builtins(pipeline: Pipeline) -> None:
    """Register the built-in ``paginate`` and ``filter`` operators on a pipeline."""
    pipeline.register_function(
        paginate, name="paginate", description="Yield a single page of a stream."
    )
    pipeline.register_function(
        filter_stream,
        name="filter",
        description="Keep stream items matching field==value predicates.",
    )

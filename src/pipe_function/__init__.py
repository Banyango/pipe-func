"""pipe-func: compose typed functions like Unix pipes, with streams."""

from pipe_function.stream import Stream
from pipe_function.pipeline import (
    Pipeline,
    pipe_func,
    register_tool,
    stream_source,
    stream_op,
)
from pipe_function.operators import (
    PaginateOptions,
    FilterOptions,
    paginate,
    filter_stream,
    register_stream_builtins,
)

__all__ = [
    "Stream",
    "Pipeline",
    "pipe_func",
    "register_tool",
    "stream_source",
    "stream_op",
    "PaginateOptions",
    "FilterOptions",
    "paginate",
    "filter_stream",
    "register_stream_builtins",
]

import types
from typing import Iterator, List

import pytest
from pydantic import BaseModel

from pipe_function import pipeline
from pipe_function.operators import (
    FilterOptions,
    PaginateOptions,
    filter_stream,
    paginate,
    register_stream_builtins,
)
from pipe_function.stream import Stream, is_stream_annotation, stream_element_type


async def _collect(stream: Stream) -> list:
    return [item async for item in stream]


class User(BaseModel):
    name: str
    age: int = 0


def _make_users(names: List[str]) -> List[User]:
    return [User(name=name, age=index) for index, name in enumerate(names)]


def _users_stream(names: List[str], counter: List[int] | None = None) -> Stream[User]:
    """Build a Stream[User] that optionally records how many items were pulled."""

    def _gen() -> Iterator[User]:
        for user in _make_users(names):
            if counter is not None:
                counter.append(1)
            yield user

    return Stream(_gen(), User)


def _create_user_pipeline(
    names: List[str], counter: List[int] | None = None
) -> pipeline.Pipeline:
    p = pipeline.Pipeline(load_registry=False)

    def getusers() -> Stream[User]:
        return _users_stream(names, counter)

    p.register_function(getusers, name="getusers")
    register_stream_builtins(p)
    return p


# --- Stream type ------------------------------------------------------------


def test_stream_should_not_consume_source_when_not_iterated() -> None:
    # Arrange
    counter: List[int] = []
    stream = _users_stream(["a", "b", "c"], counter)

    # Act - build a derived stream but never iterate it
    _ = paginate(stream, PaginateOptions(page=1, size=2))

    # Assert - nothing was pulled from the source generator
    assert counter == []


def test_stream_should_carry_element_type_when_constructed() -> None:
    # Arrange / Act
    stream = _users_stream(["a"])

    # Assert
    assert stream.element_type is User


# --- Signature validation ---------------------------------------------------


def test_extract_signature_should_flag_stream_param_when_annotated_with_stream() -> (
    None
):
    # Arrange
    def op(data: Stream[User]) -> Stream[User]:
        return data

    # Act
    params, return_type = pipeline._extract_signature(op, "op")

    # Assert
    assert params[0]["is_stream"] is True
    assert params[0]["element_type"] is User
    assert is_stream_annotation(return_type)


def test_extract_signature_should_leave_element_type_none_when_stream_is_generic() -> (
    None
):
    # Arrange
    from pipe_function.stream import T

    def op(data: Stream[T]) -> Stream[T]:
        return data

    # Act
    params, _ = pipeline._extract_signature(op, "op")

    # Assert - a TypeVar element type is only known at runtime
    assert params[0]["is_stream"] is True
    assert params[0]["element_type"] is None


def test_stream_element_type_should_return_none_when_not_a_model() -> None:
    # Arrange / Act / Assert
    assert stream_element_type(Stream[User]) is User
    assert stream_element_type(User) is None


# --- Decorators -------------------------------------------------------------


def test_stream_source_should_raise_when_return_is_not_a_stream() -> None:
    # Arrange
    mod = _reload_pipeline_module()

    def not_a_source() -> User:
        return User(name="x")

    # Act / Assert
    with pytest.raises(ValueError) as exc:
        mod.stream_source(not_a_source)
    assert "must return a Stream" in str(exc.value)


def test_stream_op_should_raise_when_first_param_is_not_a_stream() -> None:
    # Arrange
    mod = _reload_pipeline_module()

    def not_an_op(data: User) -> User:
        return data

    # Act / Assert
    with pytest.raises(ValueError) as exc:
        mod.stream_op(not_an_op)
    assert "must take a Stream" in str(exc.value)


def test_stream_source_should_register_when_return_is_a_stream() -> None:
    # Arrange
    mod = _reload_pipeline_module()

    # Act
    @mod.stream_source
    def getusers() -> Stream[User]:
        return _users_stream(["a"])

    # Assert
    assert "getusers" in mod._TOOL_REGISTRY


# --- End to end -------------------------------------------------------------


@pytest.mark.asyncio
async def test_run_should_paginate_and_filter_when_streaming_users() -> None:
    # Arrange - Tim appears on both pages; only the page-2 Tim should survive
    names = ["Tim", "Ann", "Bob", "Tim", "Cat", "Dan"]
    p = _create_user_pipeline(names)

    # Act - page size 3 -> page 2 is names[3:6] = [Tim, Cat, Dan]
    stream = await p.run("getusers | paginate {page:2, size:3} | filter {name:Tim}")
    result = await _collect(stream)

    # Assert
    assert result == [User(name="Tim", age=3)]


@pytest.mark.asyncio
async def test_run_should_return_lazy_stream_when_pipe_ends_on_a_stream() -> None:
    # Arrange
    p = _create_user_pipeline(["a", "b"])

    # Act
    result = await p.run("getusers | paginate {page:1, size:1}")

    # Assert
    assert isinstance(result, Stream)
    assert [u.name for u in await _collect(result)] == ["a"]


@pytest.mark.asyncio
async def test_run_should_only_pull_needed_items_when_paginating_lazily() -> None:
    # Arrange
    counter: List[int] = []
    p = _create_user_pipeline([str(i) for i in range(100)], counter)

    # Act - first page of 2 items; must not drain the 100-item source
    stream = await p.run("getusers | paginate {page:1, size:2}")
    result = await _collect(stream)

    # Assert
    assert [u.name for u in result] == ["0", "1"]
    assert sum(counter) == 2


# --- filter validation ------------------------------------------------------


@pytest.mark.asyncio
async def test_filter_should_raise_when_predicate_field_not_on_element_type() -> None:
    # Arrange
    stream = _users_stream(["a"])

    # Act / Assert
    with pytest.raises(ValueError) as exc:
        await _collect(filter_stream(stream, FilterOptions(nope="x")))
    assert "nope" in str(exc.value)


@pytest.mark.asyncio
async def test_filter_should_coerce_predicate_value_when_field_is_typed() -> None:
    # Arrange - age is an int; the parsed literal `{age:2}` is an int too
    p = _create_user_pipeline(["a", "b", "c", "d"])

    # Act
    stream = await p.run("getusers | filter {age:2}")
    result = await _collect(stream)

    # Assert
    assert result == [User(name="c", age=2)]


# --- schema -----------------------------------------------------------------


def test_get_function_schemas_should_emit_array_schema_when_param_is_a_stream() -> None:
    # Arrange
    p = _create_user_pipeline(["a"])

    # Act
    schema = p.get_function_schemas("filter")[0]
    data_schema = schema["input_schema"]["properties"]["data"]

    # Assert
    assert data_schema["type"] == "array"


# --- mismatch errors --------------------------------------------------------


@pytest.mark.asyncio
async def test_run_should_raise_when_stream_stage_receives_single_item() -> None:
    # Arrange
    p = pipeline.Pipeline(load_registry=False)

    def seed(data: User) -> User:
        return data

    p.register_function(seed)
    register_stream_builtins(p)

    # Act / Assert - a single-model result flowing into a stream operator
    with pytest.raises(ValueError) as exc:
        await p.run("{name:Tim} | seed | paginate {page:1}")
    assert "expects a stream" in str(exc.value)


@pytest.mark.asyncio
async def test_run_should_raise_when_single_stage_receives_stream() -> None:
    # Arrange
    p = _create_user_pipeline(["a"])

    def describe(data: User) -> str:
        return data.name

    p.register_function(describe)

    # Act / Assert
    with pytest.raises(ValueError) as exc:
        await p.run("getusers | describe")
    assert "expects a single item" in str(exc.value)


def _reload_pipeline_module() -> types.ModuleType:
    """Reload the pipeline module with a fresh registry (mirrors test_pipeline)."""
    import importlib
    import sys

    if "pipe_function.pipeline" in sys.modules:
        del sys.modules["pipe_function.pipeline"]
    return importlib.import_module("pipe_function.pipeline")

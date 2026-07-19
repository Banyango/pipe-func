from typing import AsyncIterator, List

import pytest
from pydantic import BaseModel

from pipe_function import pipeline
from pipe_function.operators import register_stream_builtins
from pipe_function.stream import Stream


class User(BaseModel):
    name: str = "Tim"


class Greeting(BaseModel):
    text: str


def _create_user(name: str = "Tim") -> User:
    return User(name=name)


async def _collect(stream: Stream) -> list:
    return [item async for item in stream]


@pytest.mark.asyncio
async def test_run_should_await_result_when_stage_is_async() -> None:
    # Arrange
    p = pipeline.Pipeline(load_registry=False)

    async def greet(data: User) -> Greeting:
        return Greeting(text=f"hello {data.name}")

    p.register_function(greet)

    # Act
    result = await p.run("{name:Tim} | greet")

    # Assert
    assert result == Greeting(text="hello Tim")


@pytest.mark.asyncio
async def test_run_should_thread_output_when_stage_is_sync() -> None:
    # Arrange
    p = pipeline.Pipeline(load_registry=False)

    def greet(data: User) -> Greeting:
        return Greeting(text=f"hello {data.name}")

    p.register_function(greet)

    # Act
    result = await p.run("{name:Tim} | greet")

    # Assert
    assert result == Greeting(text="hello Tim")


@pytest.mark.asyncio
async def test_run_should_thread_output_when_mixing_sync_and_async_stages() -> None:
    # Arrange
    p = pipeline.Pipeline(load_registry=False)

    async def uppercase(data: User) -> User:
        return User(name=data.name.upper())

    def greet(data: User) -> Greeting:
        return Greeting(text=f"hello {data.name}")

    p.register_function(uppercase)
    p.register_function(greet)

    # Act
    result = await p.run("{name:Tim} | uppercase | greet")

    # Assert
    assert result == Greeting(text="hello TIM")


@pytest.mark.asyncio
async def test_run_should_honor_and_or_when_async_stage_raises() -> None:
    # Arrange
    p = pipeline.Pipeline(load_registry=False)
    calls: List[str] = []

    async def boom() -> User:
        calls.append("boom")
        raise RuntimeError("async stage exploded")

    async def other() -> User:
        calls.append("other")
        return _create_user("Ann")

    p.register_function(boom)
    p.register_function(other)

    # Act
    result = await p.run("boom || other")

    # Assert
    assert calls == ["boom", "other"]
    assert result == User(name="Ann")


@pytest.mark.asyncio
async def test_run_should_stream_lazily_when_source_is_async() -> None:
    # Arrange
    names = ["Tim", "Ann", "Bob", "Tim", "Cat", "Dan"]
    counter: List[int] = []
    p = pipeline.Pipeline(load_registry=False)

    async def getusers() -> Stream[User]:
        async def _agen() -> AsyncIterator[User]:
            for name in names:
                counter.append(1)
                yield User(name=name)

        return Stream(_agen(), User)

    p.register_function(getusers)
    register_stream_builtins(p)

    # Act - first page of 2 items must not drain the 6-item async source
    stream = await p.run("getusers | paginate {page:1, size:2}")
    result = await _collect(stream)

    # Assert
    assert [u.name for u in result] == ["Tim", "Ann"]
    assert sum(counter) == 2

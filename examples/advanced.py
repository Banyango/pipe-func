import asyncio
import json

from pydantic import BaseModel

from pipe_function import pipeline
from copilot import CopilotClient


# Pipeline schemas
class AddInput(BaseModel):
    a: int
    b: int


class AddResult(BaseModel):
    result: int


class FormatOptions(BaseModel):
    type: str = "plain"


class SubtractInput(BaseModel):
    a: int
    b: int


class SubtractResult(BaseModel):
    result: int


class MultiplyInput(BaseModel):
    a: int
    b: int


class MultiplyResult(BaseModel):
    result: int


class DivideInput(BaseModel):
    a: int
    b: int


class DivideResult(BaseModel):
    result: float


class TextInput(BaseModel):
    text: str


class ConcatInput(BaseModel):
    a: str
    b: str


class TextLengthResult(BaseModel):
    length: int


# Pipeline Tools

# This shows a more advanced example with many tools.
# We can have thousands of tools because we use search_tools and get_tool.
# This would result in at min 3 tool calls in the simplest case, however it will save n - 1 tool calls during execution.
# You could also put the tools in the system prompt and skip search_tool, get_tool.


async def add(data: AddInput) -> AddResult:
    return AddResult(result=data.a + data.b)


async def format_result(
    data: AddResult, options: FormatOptions = FormatOptions()
) -> str:
    if options.type == "desc":
        return f"the result is {data.result}"
    return str(data.result)


async def subtract(data: SubtractInput) -> SubtractResult:
    return SubtractResult(result=data.a - data.b)


async def multiply(data: MultiplyInput) -> MultiplyResult:
    return MultiplyResult(result=data.a * data.b)


async def divide(data: DivideInput) -> DivideResult:
    return DivideResult(result=data.a / data.b)


async def to_upper(data: TextInput) -> str:
    return data.text.upper()


async def to_lower(data: TextInput) -> str:
    return data.text.lower()


async def reverse_text(data: TextInput) -> str:
    return data.text[::-1]


async def text_length(data: TextInput) -> TextLengthResult:
    return TextLengthResult(length=len(data.text))


async def capitalize_text(data: TextInput) -> str:
    return data.text.capitalize()


async def trim_text(data: TextInput) -> str:
    return data.text.strip()


async def concat_text(data: ConcatInput) -> str:
    return data.a + data.b


# Build the pipeline
PIPELINE = pipeline.Pipeline(load_registry=False)
PIPELINE.register_function(add)
PIPELINE.register_function(format_result, name="format")
PIPELINE.register_function(subtract)
PIPELINE.register_function(multiply)
PIPELINE.register_function(divide)
PIPELINE.register_function(to_upper)
PIPELINE.register_function(to_lower)
PIPELINE.register_function(reverse_text)
PIPELINE.register_function(text_length)
PIPELINE.register_function(capitalize_text)
PIPELINE.register_function(trim_text)
PIPELINE.register_function(concat_text)

## Agentic framework tool calls
## We require 3 tools here


class GetToolParams(BaseModel):
    name: str


async def search_tools() -> str:
    return json.dumps(PIPELINE.list_functions())


def get_tool(params: GetToolParams) -> str:
    try:
        return json.dumps(PIPELINE.get_function_schemas(params.name)[0])
    except ValueError as exc:
        return f"error: {exc}"


async def run(input: str) -> str:
    # parse input
    result = await PIPELINE.run(input)
    return PIPELINE.serialize(result)


# use with whatever agentic framework you want, e.g. Copilot
async def main() -> None:
    async with CopilotClient() as client:
        async with await client.create_session(
            tools=[run, search_tools, get_tool],
            available_tools=[run, search_tools, get_tool],
        ) as session:
            await session.send_and_wait(
                "Please add 5 and 3, then format the result as a string."
            )


if __name__ == "__main__":
    asyncio.run(main())

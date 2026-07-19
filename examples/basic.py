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


# Pipeline Tools
async def add(data: AddInput) -> AddResult:
    return AddResult(result=data.a + data.b)


async def format_result(
    data: AddResult, options: FormatOptions = FormatOptions()
) -> str:
    if options.type == "desc":
        return f"the result is {data.result}"
    return str(data.result)


# Build the pipeline
pipe = pipeline.Pipeline(load_registry=False)
pipe.register_function(add)
pipe.register_function(format_result, name="format")

## Agentic framework tool calls
## We require 2 tools here
## 1. list_tools: returns a list of available tools (see advanced.py for an example with a large number of tools)
## 2. run: runs the pipeline with the given input and returns the result


async def list_tools() -> list[str]:
    return json.dumps(pipe.get_function_schemas())


async def run(pipeline_input: str) -> str:
    result = await pipe.run(pipeline_input)
    return pipe.serialize(result)


# use with whatever agentic framework you want, e.g. Copilot
async def main() -> None:
    async with CopilotClient() as client:
        async with await client.create_session(
            tools=[run, list_tools],
        ) as session:
            await session.send_and_wait(
                "Please add 5 and 3, then format the result as a string."
            )


if __name__ == "__main__":
    asyncio.run(main())

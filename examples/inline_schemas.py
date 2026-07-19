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

# This shows the inline-schemas example with a small, fixed number of tools.
# All schemas are put in the system prompt up front, so the model only ever
# needs to call `run` once it has decided on a pipe expression - 1 tool call
# in the simplest case. This trades a bigger, fixed system prompt (every
# schema, every turn) for the fewest possible round trips. It doesn't scale to
# large tool counts the way search_tools/get_tool (see advanced.py) does.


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
## We require only 1 tool here
## run: runs the pipeline with the given input and returns the result


async def run(pipeline_input: str) -> str:
    result = await pipe.run(pipeline_input)
    return pipe.serialize(result)


SYSTEM = """You answer requests by composing a single pipe expression and
calling `run` exactly once.

Pipe syntax: segments separated by `|`. The first segment is a source (an
object literal like `{{a:1, b:2}}` or a source stage). Each later segment is a
stage name with optional `{{key:value}}` options, e.g.
`{{a:5, b:3}} | add | format {{type:desc}}`.

Available stages:
{schemas}
"""


# use with whatever agentic framework you want, e.g. Copilot
async def main() -> None:
    # All stage schemas live in the system prompt, not behind a tool.
    schemas = json.dumps(pipe.get_function_schemas(), indent=2)
    system = SYSTEM.format(schemas=schemas)

    async with CopilotClient() as client:
        async with await client.create_session(
            tools=[run],
            available_tools=[run],
            system_message={"mode": "replace", "content": system},
        ) as session:
            await session.send_and_wait(
                "Please add 5 and 3, then format the result as a string."
            )


if __name__ == "__main__":
    asyncio.run(main())

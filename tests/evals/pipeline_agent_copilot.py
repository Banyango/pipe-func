"""`pipeline_agent.py`, ported to the GitHub Copilot SDK.

Same idea as the Anthropic version: the agent's only capability is a `pipe-func`
`Pipeline`, exposed through a small set of meta-tools rather than one tool per
stage. The model discovers the stages with `search_tools`, then composes them
into a pipe expression and runs it with `run_pipeline`.

By default `search_tools` returns every stage's full typed input/output schema
inline, so no separate `get_tool` round trip is needed — this is the fair
comparison against `tools_agent_copilot.py`, which has every tool schema in
context from the first turn. Pass `--discover` to instead run the original
three-step loop (`search_tools` names only -> `get_tool` per stage ->
`run_pipeline`).

Run it:

    PYTHONPATH=src uv run --with github-copilot-sdk python evals/pipeline_agent_copilot.py \
        "Get me the second page of users (3 per page) named Tim."

Auth comes from the Copilot CLI login (`copilot` / `gh auth login` with a Copilot
seat); set GITHUB_TOKEN to authenticate with a token instead. COPILOT_MODEL
picks the model (default `gpt-5-mini`).
"""

import asyncio
import json
import os
import sys

from typing import Any

from pydantic import BaseModel, Field

from dotenv import load_dotenv

from copilot import CopilotClient, ToolSet, define_tool
from copilot.session import PermissionHandler
from copilot.session_events import (
    AssistantMessageData,
    AssistantUsageData,
    SessionEvent,
    ToolExecutionStartData,
)

from pipe_function import Stream

from pipeline_stages import build_pipeline

# --- The pipeline the agent drives ------------------------------------------

load_dotenv()

PIPELINE = build_pipeline()

# When True (the default), search_tools returns full schemas inline, so get_tool
# is unnecessary and dropped from the toolset. Operator-set via --discover; not a
# model choice, so it stays a clean experimental condition.
INLINE_SCHEMAS = True


# --- Serialize whatever a pipe expression produces into JSON-friendly data ---


def _serialize(value: Any) -> Any:
    if isinstance(value, Stream):
        return [_serialize(item) for item in value]
    if isinstance(value, BaseModel):
        return value.model_dump()
    return value


# --- The meta-tools the agent gets ------------------------------------------


class SearchToolsParams(BaseModel):
    pass


class GetToolParams(BaseModel):
    name: str = Field(
        description="The registered stage name, as returned by search_tools."
    )


class RunPipelineParams(BaseModel):
    pipe: str = Field(
        description=(
            "A pipe expression. The first segment is a source (an object literal like "
            "`{a:1, b:2}` or a source stage like `getusers`); each following segment is a "
            "stage name with optional `{opt:val}` options, e.g. "
            "`getusers | where_gt {field:age, value:25} | sort_by {field:age, desc:true} | limit {n:3}`."
        )
    )


@define_tool(
    description=(
        "List the pipeline's stages. By default each entry includes the stage's full "
        "typed `input_schema` and `returns`, so you can compose a pipe expression "
        "without any further lookups. Call this first."
    )
)
def search_tools(params: SearchToolsParams) -> str:
    if INLINE_SCHEMAS:
        return json.dumps(PIPELINE.get_function_schemas())
    return json.dumps(PIPELINE.list_functions())


@define_tool(
    description=(
        "Get the typed input/output schema for a single pipeline stage. Returns a JSON "
        "tool schema with `input_schema` (the stage's data model, plus its optional "
        "options model) and `returns` (the output schema). A `Stream[...]` parameter or "
        "return renders as a JSON array of the element model."
    )
)
def get_tool(params: GetToolParams) -> str:
    try:
        return json.dumps(PIPELINE.get_function_schemas(params.name)[0])
    except ValueError as exc:
        return f"error: {exc}"


@define_tool(
    description=(
        "Run a pipe expression against the pipeline and return the final stage's output "
        "as JSON."
    )
)
def run_pipeline(params: RunPipelineParams) -> str:
    try:
        return json.dumps(_serialize(PIPELINE.run(params.pipe)), default=str)
    except ValueError as exc:
        return f"error: {exc}"


SYSTEM_INLINE = """You are a data assistant backed by a typed pipeline.

The pipeline is your only capability. To answer a request:
1. Call search_tools to see the available stages and their typed input/output
   schemas.
2. Compose the stages into a single pipe expression and call run_pipeline.

Pipe syntax: segments separated by `|`. The first segment is the source (an
object literal like `{a:1, b:2}`, or a source stage like `getusers`). Each later
segment is a stage name with optional `{key:value}` options. Streams flow
through operators like `filter`, `sort_by`, `where_gt`, `limit` and `paginate`.

Multiple pipes can be combined: `a && b` runs `b` only if `a` succeeded, `a ||
b` runs `b` only if `a` failed, and `a ; b` runs both regardless. Data does not
flow across these operators — each side is its own independent pipe.

Answer the user based on what run_pipeline returns."""

SYSTEM_DISCOVER = """You are a data assistant backed by a typed pipeline.

The pipeline is your only capability. To answer a request:
1. Call search_tools to see the available stages.
2. Call get_tool on the stages you intend to use to learn their inputs/outputs.
3. Compose them into a single pipe expression and call run_pipeline.

Pipe syntax: segments separated by `|`. The first segment is the source (an
object literal like `{a:1, b:2}`, or a source stage like `getusers`). Each later
segment is a stage name with optional `{key:value}` options. Streams flow
through operators like `filter`, `sort_by`, `where_gt`, `limit` and `paginate`.

Multiple pipes can be combined: `a && b` runs `b` only if `a` succeeded, `a ||
b` runs `b` only if `a` failed, and `a ; b` runs both regardless. Data does not
flow across these operators — each side is its own independent pipe.

Answer the user based on what run_pipeline returns."""


async def main() -> None:
    global INLINE_SCHEMAS

    args = sys.argv[1:]
    if "--discover" in args:
        INLINE_SCHEMAS = False
        args = [arg for arg in args if arg != "--discover"]

    prompt = " ".join(args) or (
        "Get the second page of users with 3 per page, then only the ones named Tim."
    )

    tools = (
        [search_tools, run_pipeline]
        if INLINE_SCHEMAS
        else [search_tools, get_tool, run_pipeline]
    )
    system = SYSTEM_INLINE if INLINE_SCHEMAS else SYSTEM_DISCOVER

    input_tokens = output_tokens = tool_calls = 0
    final_answer = ""

    def on_event(event: SessionEvent) -> None:
        nonlocal input_tokens, output_tokens, tool_calls, final_answer
        match event.data:
            case ToolExecutionStartData() as data:
                tool_calls += 1
                print(f"  [tool] {data.tool_name}({json.dumps(data.arguments)})")
            case AssistantUsageData() as data:
                input_tokens += data.input_tokens or 0
                output_tokens += data.output_tokens or 0
            case AssistantMessageData() as data:
                final_answer = data.content
                print(data.content)

    async with CopilotClient(github_token=os.getenv("GITHUB_TOKEN")) as client:
        async with await client.create_session(
            model=os.getenv("COPILOT_MODEL", "gpt-5-mini"),
            on_permission_request=PermissionHandler.approve_all,
            tools=tools,
            # The pipeline is the whole agent: drop the CLI's built-in shell/file tools.
            available_tools=ToolSet().add_custom("*"),
            system_message={"mode": "replace", "content": system},
        ) as session:
            session.on(on_event)
            await session.send_and_wait(prompt)

    mode = "discover" if not INLINE_SCHEMAS else "inline-schemas"
    # Machine-readable final answer (single line) for the eval harness to grade.
    print(f"[answer] {' '.join(final_answer.split())}")
    print(
        f"\n[usage] mode={mode} tool_calls={tool_calls} "
        f"input_tokens={input_tokens} output_tokens={output_tokens} "
        f"total_tokens={input_tokens + output_tokens}"
    )


if __name__ == "__main__":
    asyncio.run(main())

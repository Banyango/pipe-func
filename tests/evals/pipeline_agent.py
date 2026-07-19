"""An agent that uses a whole `Pipeline` as its single tool.

Instead of exposing every pipeline stage to the model as its own tool, this
agent exposes the *pipeline itself*: the model discovers the available stages
with `search_tools`, inspects a stage's typed input/output with `get_tool`,
then composes them into a pipe expression and runs it with `run_pipeline`.

Three tools, one pipeline:

    search_tools()        -> list every registered stage (name + description)
    get_tool(name)        -> the input/output JSON schema for one stage
    run_pipeline(pipe)    -> execute a pipe expression, e.g.
                             "getusers | paginate {page:2, size:3} | filter {name:Tim}"

Run it:

    PYTHONPATH=src uv run --with anthropic python evals/pipeline_agent.py \
        "Get me the second page of users (3 per page) named Tim."

Requires ANTHROPIC_API_KEY (or an `ant auth login` profile).
"""

import json
import os
import sys

from typing import Any

from pydantic import BaseModel

from dotenv import load_dotenv

import anthropic
from anthropic import beta_tool

from pipe_function import Pipeline, Stream, register_stream_builtins

# --- The data + stages the pipeline exposes ---------------------------------

load_dotenv()


class User(BaseModel):
    name: str
    age: int = 0


class AddInput(BaseModel):
    a: int
    b: int


class AddResult(BaseModel):
    result: int


class FormatOptions(BaseModel):
    type: str = "plain"


def _all_users() -> list[User]:
    names = [
        "Al",
        "Bo",
        "Cy",
        "Di",
        "Ed",
        "Fu",
        "Tim",
        "Gaby",
        "Tim",
        "Hal",
        "Ivy",
        "Tim",
    ]
    return [User(name=name, age=20 + index) for index, name in enumerate(names)]


def getusers() -> Stream[User]:
    """Emit the full stream of users."""
    return Stream((user for user in _all_users()), User)


def add(data: AddInput) -> AddResult:
    """Add two integers."""
    return AddResult(result=data.a + data.b)


def format_result(data: AddResult, options: FormatOptions = FormatOptions()) -> str:
    """Render an AddResult as text."""
    if options.type == "desc":
        return f"the result is {data.result}"
    return str(data.result)


def build_pipeline() -> Pipeline:
    pipeline = Pipeline(load_registry=False)
    pipeline.register_function(
        getusers, name="getusers", description="Source a stream of all users."
    )
    pipeline.register_function(add, description="Add two integers.")
    pipeline.register_function(
        format_result, name="format", description="Render an AddResult as text."
    )
    register_stream_builtins(
        pipeline
    )  # adds the generic `paginate` and `filter` stream operators
    return pipeline


PIPELINE = build_pipeline()


# --- Serialize whatever a pipe expression produces into JSON-friendly data ---


def _serialize(value: Any) -> Any:
    if isinstance(value, Stream):
        return [_serialize(item) for item in value]
    if isinstance(value, BaseModel):
        return value.model_dump()
    return value


# --- The three tools the agent gets -----------------------------------------


# When True, search_tools returns each stage's full typed schema inline, so the
# model never needs a separate get_tool round trip. Toggled by --inline-schemas
# in main(); it's an operator-set experimental condition, not a model choice.
INLINE_SCHEMAS = False


@beta_tool
def search_tools() -> str:
    """List every stage registered on the pipeline.

    Returns a JSON array of {name, description} objects. Call this first to
    discover which stages exist before composing a pipe expression. When the
    agent is configured with inline schemas, each entry also carries its full
    `input_schema` and `returns`, so no get_tool call is needed.
    """
    if INLINE_SCHEMAS:
        return json.dumps(PIPELINE.get_function_schemas())
    return json.dumps(PIPELINE.list_functions())


@beta_tool
def get_tool(name: str) -> str:
    """Get the typed input/output schema for a single pipeline stage.

    Args:
        name: The registered stage name (as returned by search_tools).

    Returns a JSON tool schema with `input_schema` (the stage's data model,
    plus its optional options model) and `returns` (the output schema). A
    `Stream[...]` parameter or return renders as a JSON array of the element
    model.
    """
    try:
        return json.dumps(PIPELINE.get_function_schemas(name)[0])
    except ValueError as exc:
        return f"error: {exc}"


@beta_tool
def run_pipeline(pipe: str) -> str:
    """Run a pipe expression against the pipeline and return the result.

    Args:
        pipe: A pipe expression. The first segment is a source (an object
            literal like `{a:1, b:2}` or a source stage like `getusers`);
            each following segment is a stage name with optional `{opt:val}`
            options, e.g. `getusers | paginate {page:2, size:3} | filter {name:Tim}`.

    Returns the final stage's output as JSON.
    """
    try:
        return json.dumps(_serialize(PIPELINE.run(pipe)), default=str)
    except ValueError as exc:
        return f"error: {exc}"


# Two-step loop: search_tools already returns full schemas, so get_tool is gone.
SYSTEM_INLINE = """You are a data assistant backed by a typed pipeline.

The pipeline is your only capability. To answer a request:
1. Call search_tools to see the available stages and their typed input/output
   schemas.
2. Compose the stages into a single pipe expression and call run_pipeline.

Pipe syntax: segments separated by `|`. The first segment is the source (an
object literal like `{a:1, b:2}`, or a source stage). Each later segment is a
stage name with optional `{key:value}` options. Streams flow through stages
like `paginate` and `filter`.

Multiple pipes can be combined: `a && b` runs `b` only if `a` succeeded, `a ||
b` runs `b` only if `a` failed, and `a ; b` runs both regardless. Data does not
flow across these operators — each side is its own independent pipe.

Answer the user based on what run_pipeline returns."""

# Three-step loop: discover names, then fetch each schema with get_tool.
SYSTEM_DISCOVER = """You are a data assistant backed by a typed pipeline.

The pipeline is your only capability. To answer a request:
1. Call search_tools to see the available stages.
2. Call get_tool on the stages you intend to use to learn their inputs/outputs.
3. Compose them into a single pipe expression and call run_pipeline.

Pipe syntax: segments separated by `|`. The first segment is the source (an
object literal like `{a:1, b:2}`, or a source stage). Each later segment is a
stage name with optional `{key:value}` options. Streams flow through stages
like `paginate` and `filter`.

Multiple pipes can be combined: `a && b` runs `b` only if `a` succeeded, `a ||
b` runs `b` only if `a` failed, and `a ; b` runs both regardless. Data does not
flow across these operators — each side is its own independent pipe.

Answer the user based on what run_pipeline returns."""


def main() -> None:
    global INLINE_SCHEMAS

    args = sys.argv[1:]
    if "--inline-schemas" in args:
        INLINE_SCHEMAS = True
        args = [arg for arg in args if arg != "--inline-schemas"]

    prompt = " ".join(args) or (
        "Get the second page of users with 3 per page, then only the ones named Tim."
    )

    # Inline mode drops get_tool entirely; discovery mode keeps it.
    tools = (
        [search_tools, run_pipeline]
        if INLINE_SCHEMAS
        else [search_tools, get_tool, run_pipeline]
    )
    system = SYSTEM_INLINE if INLINE_SCHEMAS else SYSTEM_DISCOVER

    api_key = os.getenv("CLAUDE_CODE_OAUTH_TOKEN")

    client = anthropic.Anthropic(api_key=api_key)
    runner = client.beta.messages.tool_runner(
        model="claude-opus-4-8",
        max_tokens=4096,
        tools=tools,
        system=system,
        messages=[{"role": "user", "content": prompt}],
    )

    input_tokens = output_tokens = tool_calls = 0
    for message in runner:
        if message.usage is not None:
            input_tokens += message.usage.input_tokens
            output_tokens += message.usage.output_tokens
        for block in message.content:
            if block.type == "text":
                print(block.text)
            elif block.type == "tool_use":
                tool_calls += 1
                print(f"  [tool] {block.name}({json.dumps(block.input)})")

    mode = "inline-schemas" if INLINE_SCHEMAS else "discover"
    print(
        f"\n[usage] mode={mode} tool_calls={tool_calls} "
        f"input_tokens={input_tokens} output_tokens={output_tokens} "
        f"total_tokens={input_tokens + output_tokens}"
    )


if __name__ == "__main__":
    main()

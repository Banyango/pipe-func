"""The same agent as `pipeline_agent.py`, but *without* a pipeline.

Where `pipeline_agent.py` exposes one composable pipeline behind three tools,
this agent takes the conventional approach: every stage is its own tool, and
the model is responsible for chaining them — calling one, reading its JSON
output, and feeding that output into the next call by hand.

Five tools, no pipeline:

    get_users()                       -> the full list of users as JSON
    paginate(items, page, size)       -> one page of a JSON list
    filter_by_name(items, name)       -> keep list items whose name matches
    add(a, b)                         -> a + b
    format_result(result, type)       -> render a number as text

To answer "second page of users (3 per page) named Tim", the model must call
get_users, paste its result into paginate, then paste *that* into
filter_by_name. Compare with `pipeline_agent.py`, where the model writes one
`getusers | paginate {page:2, size:3} | filter {name:Tim}` expression and the
pipeline threads the intermediate streams for it.

Run it:

    uv run --with anthropic python examples/tools_agent.py \
        "Get me the second page of users (3 per page) named Tim."

Requires ANTHROPIC_API_KEY (or an `ant auth login` profile). Note this example
does not import `pipe_func` at all, so it needs no PYTHONPATH.
"""

import json
import sys

from pydantic import BaseModel

import anthropic
from anthropic import beta_tool


# --- The data the tools operate on ------------------------------------------


class User(BaseModel):
    name: str
    age: int = 0


def _all_users() -> list[dict]:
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
    return [
        User(name=name, age=20 + index).model_dump()
        for index, name in enumerate(names)
    ]


# --- One tool per stage -----------------------------------------------------
#
# Each tool takes and returns JSON. Because there is no pipeline to hold the
# intermediate values, the model has to carry each tool's output forward into
# the arguments of the next call itself.


@beta_tool
def get_users() -> str:
    """List every user.

    Returns a JSON array of {name, age} objects. This is the source data for
    the paginate and filter_by_name tools.
    """
    return json.dumps(_all_users())


@beta_tool
def paginate(items: str, page: int, size: int) -> str:
    """Return a single page of a JSON list.

    Args:
        items: A JSON array (e.g. the output of get_users).
        page: 1-based page number.
        size: Number of items per page.

    Returns the selected slice as a JSON array.
    """
    try:
        rows = json.loads(items)
    except json.JSONDecodeError as exc:
        return f"error: items is not valid JSON ({exc})"
    if page < 1 or size < 1:
        return "error: page and size must be >= 1"
    start = (page - 1) * size
    return json.dumps(rows[start : start + size])


@beta_tool
def filter_by_name(items: str, name: str) -> str:
    """Keep only the list items whose `name` field equals the given name.

    Args:
        items: A JSON array of objects (e.g. the output of get_users or
            paginate).
        name: The exact name to keep.

    Returns the matching items as a JSON array.
    """
    try:
        rows = json.loads(items)
    except json.JSONDecodeError as exc:
        return f"error: items is not valid JSON ({exc})"
    return json.dumps([row for row in rows if row.get("name") == name])


@beta_tool
def add(a: int, b: int) -> str:
    """Add two integers.

    Returns a JSON object {"result": a + b}.
    """
    return json.dumps({"result": a + b})


@beta_tool
def format_result(result: int, type: str = "plain") -> str:
    """Render a numeric result as text.

    Args:
        result: The number to render (e.g. the `result` field returned by add).
        type: "plain" for just the number, "desc" for a full sentence.
    """
    if type == "desc":
        return f"the result is {result}"
    return str(result)


SYSTEM = """You are a data assistant with a set of small tools.

Each tool does one thing and returns JSON. There is no pipeline: to combine
tools you must call one, read its JSON result, and pass that result into the
arguments of the next tool yourself.

For example, to get a page of users and then filter it: call get_users, take
its JSON array and pass it as `items` to paginate, then take paginate's JSON
array and pass it as `items` to filter_by_name. Answer the user based on the
final tool result."""


def main() -> None:
    prompt = " ".join(sys.argv[1:]) or (
        "Get the second page of users with 3 per page, then only the ones named Tim."
    )

    client = anthropic.Anthropic()
    runner = client.beta.messages.tool_runner(
        model="claude-opus-4-8",
        max_tokens=4096,
        tools=[get_users, paginate, filter_by_name, add, format_result],
        system=SYSTEM,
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

    print(
        f"\n[usage] tool_calls={tool_calls} "
        f"input_tokens={input_tokens} output_tokens={output_tokens} "
        f"total_tokens={input_tokens + output_tokens}"
    )


if __name__ == "__main__":
    main()

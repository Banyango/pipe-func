"""`tools_agent.py`, ported to the GitHub Copilot SDK — the flat-tools baseline.

The conventional counterpart to `pipeline_agent_copilot.py`: instead of one
composable pipeline behind a couple of meta-tools, every stage is its own tool
and the model chains them by hand — calling one, reading its JSON output, and
feeding that output into the next call's arguments itself.

The toolset mirrors the pipeline's registry one-for-one (see `agent_data.py`):
one source per table plus the generic list operators (paginate, filter,
where_gt, where_lt, sort_by, limit, skip, distinct, join, count). Every
collection tool takes a JSON array and returns a JSON array, so the model
carries intermediate results forward through its own context.

Rather than hand all fourteen stage tools to the model up front, the agent only
gets two meta-tools — the same `search_tools`/dispatcher shape as the pipeline
port. The model calls `search_tools` to discover the stages and their typed
input schemas, then invokes each one through the generic `call_tool` dispatcher.
This keeps the flat toolset out of the model's context until it is searched for,
the deferred-discovery counterpart to the pipeline's `search_tools`/
`run_pipeline`.

Run it:

    uv run --with github-copilot-sdk python examples/tools_agent_copilot.py \
        "Get me the second page of users (3 per page) named Tim."

Auth comes from the Copilot CLI login (`copilot` / `gh auth login` with a Copilot
seat); set GITHUB_TOKEN to authenticate with a token instead. COPILOT_MODEL
picks the model (default `gpt-5-mini`).
"""

import asyncio
import json
import os
import sys

from pydantic import BaseModel, Field

from dotenv import load_dotenv

from copilot import CopilotClient, Tool, ToolInvocation, ToolSet, define_tool
from copilot.session import PermissionHandler
from copilot.session_events import (
    AssistantMessageData,
    AssistantUsageData,
    SessionEvent,
    ToolExecutionStartData,
)

import agent_data as data

load_dotenv()


# --- One tool per stage -----------------------------------------------------
#
# Each tool takes and returns JSON. Because there is no pipeline to hold the
# intermediate values, the model has to carry each tool's output forward into
# the arguments of the next call itself.


def _load(items: str) -> list[dict]:
    return json.loads(items)


class NoParams(BaseModel):
    pass


class PaginateParams(BaseModel):
    items: str = Field(description="A JSON array (e.g. the output of a source tool).")
    page: int = Field(description="1-based page number.")
    size: int = Field(description="Number of items per page.")


class FilterParams(BaseModel):
    items: str = Field(description="A JSON array of objects.")
    field: str = Field(description="The field to match on, e.g. 'name' or 'grade'.")
    value: str = Field(description="The value to keep (compared as a string).")


class SortByParams(BaseModel):
    items: str = Field(description="A JSON array of objects.")
    field: str = Field(description="The field to sort on, e.g. 'age' or 'name'.")
    desc: bool = Field(default=False, description="Sort descending when true.")


class CountParams(BaseModel):
    items: str = Field(description="A JSON array of objects.")
    n: int = Field(description="How many items.")


class CompareParams(BaseModel):
    items: str = Field(description="A JSON array of objects.")
    field: str = Field(description="The numeric field to compare, e.g. 'age'.")
    value: float = Field(description="The threshold to compare against.")


class DistinctParams(BaseModel):
    items: str = Field(description="A JSON array of objects.")
    field: str = Field(description="The field to dedupe on, e.g. 'name'.")


class ItemsParams(BaseModel):
    items: str = Field(description="A JSON array of objects.")


class JoinParams(BaseModel):
    items: str = Field(
        description="A JSON array of objects (the left side of the join)."
    )
    right: str = Field(
        description="The table to join against: one of "
        "users, courses, tags, enrollments, course_tags."
    )
    left_on: str = Field(description="The field on the left items to match.")
    right_on: str = Field(description="The field on the right table to match.")


# --- sources: one tool per table --------------------------------------------


@define_tool(
    description="List every user. Returns a JSON array of {user_id, name, age}."
)
def get_users(params: NoParams) -> str:
    return json.dumps(data.USERS)


@define_tool(
    description="List every course. Returns a JSON array of {course_id, title, difficulty}."
)
def get_courses(params: NoParams) -> str:
    return json.dumps(data.COURSES)


@define_tool(description="List every tag. Returns a JSON array of {tag_id, tag}.")
def get_tags(params: NoParams) -> str:
    return json.dumps(data.TAGS)


@define_tool(
    description="List every enrollment (user<->course). Returns {user_id, course_id, grade}."
)
def get_enrollments(params: NoParams) -> str:
    return json.dumps(data.ENROLLMENTS)


@define_tool(
    description="List every course-tag link (course<->tag). Returns {course_id, tag_id}."
)
def get_course_tags(params: NoParams) -> str:
    return json.dumps(data.COURSE_TAGS)


@define_tool(
    description="List every instructor. Returns {instructor_id, instructor_name, expertise}."
)
def get_instructors(params: NoParams) -> str:
    return json.dumps(data.INSTRUCTORS)


@define_tool(
    description="List every course-instructor link (course<->instructor). "
    "Returns {course_id, instructor_id}."
)
def get_course_instructors(params: NoParams) -> str:
    return json.dumps(data.COURSE_INSTRUCTORS)


@define_tool(
    description="List every video. Returns {video_id, video_title, duration_min}."
)
def get_videos(params: NoParams) -> str:
    return json.dumps(data.VIDEOS)


@define_tool(
    description="List every course-video link (course<->video). "
    "Returns {course_id, video_id, position}."
)
def get_course_videos(params: NoParams) -> str:
    return json.dumps(data.COURSE_VIDEOS)


@define_tool(
    description="List every user-video like (user<->video). Returns {user_id, video_id}."
)
def get_user_video_likes(params: NoParams) -> str:
    return json.dumps(data.USER_VIDEO_LIKES)


@define_tool(
    description="List every video comment. Returns {comment_id, video_id, user_id, body}."
)
def get_video_comments(params: NoParams) -> str:
    return json.dumps(data.VIDEO_COMMENTS)


@define_tool(description="List every quiz. Returns {quiz_id, course_id, quiz_title}.")
def get_quizzes(params: NoParams) -> str:
    return json.dumps(data.QUIZZES)


@define_tool(
    description="List every quiz attempt (user<->quiz). Returns {user_id, quiz_id, score}."
)
def get_quiz_attempts(params: NoParams) -> str:
    return json.dumps(data.QUIZ_ATTEMPTS)


# --- generic list operators -------------------------------------------------


@define_tool(
    description="Return a single page of a JSON list (1-based page, given size)."
)
def paginate(params: PaginateParams) -> str:
    try:
        return json.dumps(
            data.rows_paginate(_load(params.items), params.page, params.size)
        )
    except ValueError as exc:
        return f"error: {exc}"


@define_tool(
    description="Keep only the list items whose `field` equals `value` (compared as strings)."
)
def filter(params: FilterParams) -> str:
    try:
        return json.dumps(
            data.rows_filter(_load(params.items), params.field, params.value)
        )
    except ValueError as exc:
        return f"error: {exc}"


@define_tool(
    description="Sort a JSON list of objects by a field (desc=true for descending)."
)
def sort_by(params: SortByParams) -> str:
    try:
        return json.dumps(
            data.rows_sort_by(_load(params.items), params.field, params.desc)
        )
    except ValueError as exc:
        return f"error: {exc}"


@define_tool(description="Keep the first n items of a JSON list.")
def limit(params: CountParams) -> str:
    return json.dumps(data.rows_limit(_load(params.items), params.n))


@define_tool(description="Drop the first n items of a JSON list.")
def skip(params: CountParams) -> str:
    return json.dumps(data.rows_skip(_load(params.items), params.n))


@define_tool(
    description="Keep items where the given numeric field is greater than value."
)
def where_gt(params: CompareParams) -> str:
    try:
        return json.dumps(
            data.rows_where_gt(_load(params.items), params.field, params.value)
        )
    except ValueError as exc:
        return f"error: {exc}"


@define_tool(description="Keep items where the given numeric field is less than value.")
def where_lt(params: CompareParams) -> str:
    try:
        return json.dumps(
            data.rows_where_lt(_load(params.items), params.field, params.value)
        )
    except ValueError as exc:
        return f"error: {exc}"


@define_tool(description="Keep the first item for each distinct value of a field.")
def distinct(params: DistinctParams) -> str:
    try:
        return json.dumps(data.rows_distinct(_load(params.items), params.field))
    except ValueError as exc:
        return f"error: {exc}"


@define_tool(
    description=(
        "Inner-join a JSON list with another table by name, matching left_on==right_on "
        "and merging both sides' fields. `right` is one of users, courses, tags, "
        "enrollments, course_tags."
    )
)
def join(params: JoinParams) -> str:
    right_rows = data.TABLES.get(params.right)
    if right_rows is None:
        return f"error: unknown table {params.right!r} (valid: {sorted(data.TABLES)})"
    try:
        return json.dumps(
            data.rows_join(
                _load(params.items), right_rows, params.left_on, params.right_on
            )
        )
    except ValueError as exc:
        return f"error: {exc}"


@define_tool(description='Count the items in a JSON list. Returns {"count": n}.')
def count(params: ItemsParams) -> str:
    return json.dumps({"count": data.rows_count(_load(params.items))})


STAGE_TOOLS = [
    get_users,
    get_courses,
    get_tags,
    get_enrollments,
    get_course_tags,
    get_instructors,
    get_course_instructors,
    get_videos,
    get_course_videos,
    get_user_video_likes,
    get_video_comments,
    get_quizzes,
    get_quiz_attempts,
    paginate,
    filter,
    sort_by,
    limit,
    skip,
    where_gt,
    where_lt,
    distinct,
    join,
    count,
]

# Keyed by name so `call_tool` can dispatch to the right stage handler.
REGISTRY = {tool.name: tool for tool in STAGE_TOOLS}


# --- The meta-tools the agent actually gets ---------------------------------
#
# The stage tools above are never handed to the model directly. Instead it
# discovers them with `search_tools` (which returns each stage's typed schema)
# and invokes them through the generic `call_tool` dispatcher — the flat-tools
# analog of the pipeline port's `search_tools` / `run_pipeline`.


def _tool_schema(tool: Tool) -> dict:
    return {
        "name": tool.name,
        "description": tool.description,
        "input_schema": tool.parameters or {"type": "object", "properties": {}},
    }


class SearchToolsParams(BaseModel):
    query: str = Field(
        default="",
        description=(
            "Optional substring to match against tool names and descriptions. "
            "Omit to list every tool."
        ),
    )


class CallToolParams(BaseModel):
    name: str = Field(description="The tool name, as returned by search_tools.")
    arguments: dict = Field(
        default_factory=dict,
        description="The tool's arguments as a JSON object matching its input_schema.",
    )


@define_tool(
    description=(
        "List the available tools. Each entry includes the tool's name, description, "
        "and full typed `input_schema`, so you can call it with call_tool without any "
        "further lookups. Optionally pass a `query` substring to filter. Call this first."
    )
)
def search_tools(params: SearchToolsParams) -> str:
    query = params.query.lower().strip()
    matches = [
        tool
        for tool in STAGE_TOOLS
        if not query or query in tool.name.lower() or query in tool.description.lower()
    ]
    return json.dumps([_tool_schema(tool) for tool in matches])


@define_tool(
    description=(
        "Invoke a tool by name with the given arguments (a JSON object matching its "
        "input_schema, from search_tools). Returns the tool's JSON result."
    )
)
async def call_tool(params: CallToolParams) -> str:
    tool = REGISTRY.get(params.name)
    if tool is None or tool.handler is None:
        return f"error: unknown tool {params.name!r}"
    result = await tool.handler(
        ToolInvocation(tool_name=params.name, arguments=params.arguments)
    )
    if result.result_type != "success":
        return f"error: {result.error or result.text_result_for_llm}"
    return result.text_result_for_llm


META_TOOLS = [search_tools, call_tool]


SYSTEM = """You are a data assistant with a set of small tools.

You start with two meta-tools: `search_tools` and `call_tool`. The actual data
tools are not visible until you look them up.

1. Call search_tools to see the available tools and their typed input schemas.
2. Invoke a tool by passing its name and arguments to call_tool.

Each tool does one thing and returns JSON. There is no pipeline: to combine
tools you call one via call_tool, read its JSON result, and pass that result
into the arguments of the next call_tool yourself.

For example, to get users older than 25, sorted, top few: call_tool get_users,
pass its JSON array as `items` to call_tool where_gt (field=age, value=25), pass
that array to call_tool sort_by, then pass that to call_tool limit. Use call_tool
join to combine tables (e.g. users with enrollments on user_id). Answer the user
based on the final tool result."""


async def main() -> None:
    prompt = " ".join(sys.argv[1:]) or (
        "Get the second page of users with 3 per page, then only the ones named Tim."
    )

    input_tokens = output_tokens = tool_calls = 0
    final_answer = ""

    def on_event(event: SessionEvent) -> None:
        nonlocal input_tokens, output_tokens, tool_calls, final_answer
        match event.data:
            case ToolExecutionStartData() as data_:
                tool_calls += 1
                print(f"  [tool] {data_.tool_name}({json.dumps(data_.arguments)})")
            case AssistantUsageData() as data_:
                input_tokens += data_.input_tokens or 0
                output_tokens += data_.output_tokens or 0
            case AssistantMessageData() as data_:
                final_answer = data_.content
                print(data_.content)

    async with CopilotClient(github_token=os.getenv("GITHUB_TOKEN")) as client:
        async with await client.create_session(
            model=os.getenv("COPILOT_MODEL", "gpt-5-mini"),
            on_permission_request=PermissionHandler.approve_all,
            tools=META_TOOLS,
            # Keep the flat toolset the whole agent: drop the CLI's built-in tools.
            available_tools=ToolSet().add_custom("*"),
            system_message={"mode": "replace", "content": SYSTEM},
        ) as session:
            session.on(on_event)
            await session.send_and_wait(prompt)

    # Machine-readable final answer (single line) for the eval harness to grade.
    print(f"[answer] {' '.join(final_answer.split())}")
    print(
        f"\n[usage] mode=flat-search tool_calls={tool_calls} "
        f"input_tokens={input_tokens} output_tokens={output_tokens} "
        f"total_tokens={input_tokens + output_tokens}"
    )


if __name__ == "__main__":
    asyncio.run(main())

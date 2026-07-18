# Examples

## `pipeline_agent.py` — a pipeline as an agent's single tool

An LLM agent whose only capability is a `pipe-func` `Pipeline`. Rather than
exposing every stage as a separate tool, it exposes the pipeline through three
tools and lets the model discover and compose stages itself:

| Tool | Backed by | Purpose |
| --- | --- | --- |
| `search_tools()` | `Pipeline.list_functions()` | List every stage (name + description). |
| `get_tool(name)` | `Pipeline.get_function_schemas(name)` | The typed input/output JSON schema for one stage. |
| `run_pipeline(pipe)` | `Pipeline.run(pipe)` | Execute a pipe expression and return the result as JSON. |

The agent's loop is: **`search_tools` → `get_tool` on the stages it needs →
compose a pipe expression → `run_pipeline`**. A `Stream[...]` parameter or
return renders in `get_tool` as a JSON `array` of the element model, so the
model can see that `getusers` emits many `User`s and that `filter`/`paginate`
take a stream in and return a stream out.

The demo pipeline registers a stream source (`getusers`), the built-in stream
operators (`paginate`, `filter`), and the single-model `add`/`format` stages —
so the agent can drive both a stream pipe and a scalar pipe:

```
getusers | paginate {page:2, size:3} | filter {name:Tim}
{a:1, b:2} | add | format {type:desc}
```

Independent pipes can also be combined with `&&`, `||` and `;`: `&&` guards on
success (`a && b` runs `b` only if `a` succeeded), `||` falls back on failure
(`a || b` runs `b` only if `a` failed), and `;` always runs both regardless —
data doesn't cross these operators, e.g.:

```
getusers | filter {name:Tim} || getadmins
```

### Run it

Built on the Anthropic **Tool Runner** (`client.beta.messages.tool_runner`)
with `claude-opus-4-8`. Needs the `anthropic` SDK and `ANTHROPIC_API_KEY` (or an
`ant auth login` profile):

```bash
PYTHONPATH=src uv run --with anthropic python examples/pipeline_agent.py \
    "Get the second page of users, 3 per page, then only the ones named Tim."
```

Omit the prompt argument to use the built-in default question.

#### `--inline-schemas` — skip the `get_tool` round trips

By default the agent runs a three-step loop (`search_tools` → `get_tool` per
stage → `run_pipeline`), so it pays a discovery tax that `tools_agent.py` — which
has every tool schema in context from the first turn — does not. Pass
`--inline-schemas` to make `search_tools` return each stage's full typed schema
inline; `get_tool` is dropped from the toolset and the loop collapses to two
steps (`search_tools` → `run_pipeline`):

```bash
PYTHONPATH=src uv run --with anthropic python examples/pipeline_agent.py \
    --inline-schemas \
    "Get the second page of users, 3 per page, then only the ones named Tim."
```

This gives a third benchmark arm — **pipeline + schemas-in-context** — that
isolates the pipe-threading benefit from the deferred-discovery cost. The
`[usage]` line reports `mode=inline-schemas` or `mode=discover` accordingly.

Both agents print a `[usage]` summary line when they finish — the number of
tool calls the model made plus the input/output/total token totals across the
run — so the approaches can be compared directly.

## `tools_agent.py` — the same agent *without* a pipeline

The same capabilities as `pipeline_agent.py`, built the conventional way: every
stage is its own tool and the model chains them by hand, reading each tool's
JSON output and passing it into the next call's arguments.

| Tool | Purpose |
| --- | --- |
| `get_users()` | The full list of users as JSON. |
| `paginate(items, page, size)` | One page of a JSON list. |
| `filter_by_name(items, name)` | Keep list items whose `name` matches. |
| `add(a, b)` | Add two integers. |
| `format_result(result, type)` | Render a number as text. |

The contrast is the point. Here the model has to orchestrate — `get_users` →
paste result into `paginate` → paste *that* into `filter_by_name` — carrying the
intermediate JSON forward itself. In `pipeline_agent.py` the model writes a
single `getusers | paginate {page:2, size:3} | filter {name:Tim}` expression and
the pipeline threads the intermediate streams. This example imports no
`pipe_func`, so it needs no `PYTHONPATH`:

```bash
uv run --with anthropic python examples/tools_agent.py \
    "Get the second page of users, 3 per page, then only the ones named Tim."
```

Omit the prompt argument to use the built-in default question.

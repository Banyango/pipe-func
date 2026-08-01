<p align="center">
  <picture>
    <img src="assets/logo.svg" width="128" alt="Pipe-func">
  </picture>
</p>

<h1 align="center">Pipe-Function</h1>

<p align="center">
  <em>Fast Tool calls using unix-like pipes</em>
</p>

<p align="center">
  <img src="tests/evals/results.png" width="720" alt="Eval results: pipeline agent vs. flat-tools agent">
</p>

<p align="center">
  <img src="https://img.shields.io/github/stars/Banyango/pipe-func?style=flat-square&color=111111&label=stars" alt="Stars">
  <img src="https://img.shields.io/github/v/release/Banyango/pipe-func?style=flat-square&color=111111&label=release" alt="Release">
  <img src="https://img.shields.io/badge/license-MIT-111111?style=flat-square" alt="MIT license">
</p>

> Better tool calls

`pipe-function` Optimize your tool calls by expressing them like a Unix pipe. Each stage is typed and validated, so you can compose them without guesswork.

```
{a:1, b:2} | add | format {type:desc}
readfile {name:test.txt} && readfile {name:other.txt} | merge | format
```

Every value that flows between stages is a validated [Pydantic](https://docs.pydantic.dev/) model, so each step gets exactly the typed input it declared — no dict-shuffling, no guesswork.

---

## Benefits

Using the pipe function you can compose very complex tool calls into a single expression. That means you save on number of turns and number of tokens. It's especially useful when you have a lot of tools.



## Highlights

- **Typed by construction** — each stage takes a Pydantic `BaseModel` as input; data is validated as it enters every step.
- **Pipe expressions** — express a whole flow as one string: `source | transform | render {opt:val}`.
- **Optional per-stage options** — a second `options` model configures a stage inline (`format {type:desc}`); it's always optional.
- **Source functions** — start a pipe from a generator that produces the first model instead of a literal.
- **Lazy streams** — a stage can emit a `Stream[T]` of many models; operators like `paginate` and `filter` compose lazily (`getusers | paginate {page:2} | filter {name:Tim}`).
- **Zero ceremony** — decorate a function with `@pipe_func` or register it directly on a `Pipeline`.

---

## Installation

The project is managed with [uv](https://docs.astral.sh/uv/):

```bash
uv add pipe-function
```
---

## Quick start

```python
import asyncio

from pydantic import BaseModel
from pipe_function.pipeline import pipe_func, Pipeline


# 1. Define typed models for what flows through the pipe.
class AddInput(BaseModel):
    a: int
    b: int


class AddResult(BaseModel):
    result: int


class FormatOptions(BaseModel):
    type: str = "plain"


# 2. Register functions as pipeline stages. Stages may be sync or `async def`
#    — the engine awaits a stage's result only when it's awaitable.
@pipe_func
def add(data: AddInput) -> AddResult:
    return AddResult(result=data.a + data.b)


@pipe_func(name="format")
def format_result(data: AddResult, options: FormatOptions = FormatOptions()) -> str:
    if options.type == "desc":
        return f"the result is {data.result}"
    return str(data.result)


# 3. Build a pipeline and run a pipe expression. `run()` is a coroutine.
pipeline = Pipeline()


async def main() -> None:
    print(await pipeline.run("{a:1, b:2} | add | format"))              # -> "3"
    print(await pipeline.run("{a:1, b:2} | add | format {type:desc}"))  # -> "the result is 3"


asyncio.run(main())
```

---

## Streams

Some stages don't produce a single model — they produce *many*. A `Stream[T]`
is a **lazy, typed** sequence of models that flows through the pipe just like a
single value does, so you can express things like:

```
getusers | paginate {page:2} | filter {name:Tim}
```

- `getusers` is a **stream source**: it emits a `Stream[User]`.
- `paginate {page:2}` and `filter {name:Tim}` are **stream operators**: they
  take a stream in and return a stream out.

Nothing runs until you iterate the result, so `paginate` only pulls the items
it needs and `filter` never materializes the whole source. Streams are
iterated with `async for` — the source itself can be a plain sync iterable or
an `async def` generator; either way the pipeline consumes it the same way.

```python
import asyncio

from pydantic import BaseModel
from pipe_function import Pipeline, Stream, stream_source, stream_op, register_stream_builtins


class User(BaseModel):
  name: str
  age: int = 0


pipeline = Pipeline(load_registry=False)


@stream_source
def getusers() -> Stream[User]:
  users = (User(name=n, age=i) for i, n in enumerate(fetch_all_users()))
  return Stream(users, User)


pipeline.register_function(getusers, name="getusers")
register_stream_builtins(pipeline)  # adds `paginate` and `filter`


async def main() -> None:
  result = await pipeline.run("getusers | paginate {page:2} | filter {name:Tim}")
  users = [user async for user in result]  # -> [User(name="Tim", ...), ...]  (evaluated here, lazily)
  print(users)


asyncio.run(main())
```

`run()` returns the final `Stream` **without consuming it** — iterate it with
`async for` (or collect with `[item async for item in result]`) to pull the
values.


### Built-in operators

`register_stream_builtins(pipeline)` adds two generic operators that work on any
stream:

| Operator | Options | Behavior |
| --- | --- | --- |
| `paginate` | `{page:int=1, size:int=20}` | Lazily yield one 1-based page. |
| `filter` | dynamic `{field:value, ...}` | Keep items where every `field == value`. |

`filter`'s predicates are validated against the stream's element type — an
unknown field raises rather than silently matching nothing:

```python
await pipeline.run("getusers | filter {name:Tim}")     # ok
await pipeline.run("getusers | filter {nope:1}")        # ValueError: 'nope' not a field of User
```

Stream stages also expose LLM tool schemas: a `Stream[M]` parameter or return
is rendered as a JSON Schema `array` of the element model (see
[Exposing stages as LLM tools](#exposing-stages-as-llm-tools)).

---

## Registering functions

There are two equivalent ways to register a stage.

### Decorator (module-level registry)

```python
@pipe_func
def add(data: AddInput) -> AddResult: ...

@pipe_func(name="format", description="Render the result")
def format_result(data: AddResult, options: FormatOptions = FormatOptions()) -> str: ...
```

Decorated functions land in a module-level registry. A `Pipeline()` loads them all by default.

### Sync vs. async stages

`Pipeline.run` is a coroutine, and a stage may be a plain function or `async
def` — its result is awaited only when it's actually awaitable, so both kinds
run through the same call. A sync stage still runs directly on the event
loop, though: it is **not** offloaded to a thread, so blocking work inside one
(network calls, file I/O, `time.sleep`) stalls every other coroutine until it
returns. Write any stage that blocks as `async def` (and `await` the
underlying I/O, or wrap it with `asyncio.to_thread`) rather than doing
blocking work in a sync stage.

### Directly on a Pipeline

```python
pipeline = Pipeline(load_registry=False)   # start empty, ignore the global registry
pipeline.register_function(add)
pipeline.register_function(format_result, name="format")
```

Use `load_registry=False` when you want an isolated pipeline that doesn't pick up globally registered functions.

---

## Exposing stages as LLM tools

Because every stage already declares typed Pydantic models, a `Pipeline` can
hand an LLM ready-made tool definitions. `get_function_schemas()` returns
Anthropic-style tool schemas — `name`, `description`, an `input_schema` for the
parameters, plus a `returns` schema for the output:

```python
schemas = pipeline.get_function_schemas(["add", "format"])
# -> [{"name": "add", "description": ..., "input_schema": {...}, "returns": {...}}, ...]
```

The `input_schema` exposes the stage's `data` model (required) and, when
present, its `options` model (optional). Pass `names=None` to get every
registered stage. The result is JSON-serializable and drops straight into a
tool-calling request — remove the extra `returns` key first if your provider
rejects unknown fields.

---

## Eval results

Comparing a pipeline agent to a flat-tools baseline

| | pipeline | flat tools |
|---|---|---|
| Accuracy | 12/12 | 12/12 |
| Mean tool calls | 2.8 | 7.2 |
| Mean total tokens | 10,386 | 28,589 |

Both agents answer every question correctly. The pipeline agent gets there with
**61% fewer tool calls and 64% fewer tokens**, because it composes the whole
query once instead of round-tripping each intermediate result through the
model's context.

### Keeping the baseline honest

The flat-tools agent does **not** get all fourteen tools declared up front.
It gets the same two meta-tools as the pipeline agent — `search_tools` to
discover the stages and their typed schemas, and a generic `call_tool`
dispatcher — so both agents start from deferred discovery and neither pays for
the full toolset sitting in its context from turn one.

That is a deliberate handicap **in the baseline's favour**, and it costs the
baseline one tool call: a conventional flat-tools agent with its tools declared
up front would skip the opening `search_tools` call. Read the tool-call gap as
**2.8 vs. ~6.2** if you want the comparison against a conventional setup. The
token gap is not affected in the same direction — declaring fourteen tools up
front adds their schemas to every request, so a conventional baseline would
likely spend *more* tokens, not fewer.

## Testing

```bash
PYTHONPATH=src uv run pytest
```

Tests live in `tests/unit/` and follow the project's
`test_[method]_should_[behavior]_when_[condition]` naming convention (see [`AGENTS.md`](./AGENTS.md)).

---

## License

See the repository for license details.

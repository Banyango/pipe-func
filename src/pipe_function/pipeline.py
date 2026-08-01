"""Pipeline and tool decorator.

This module provides a simple registry for "tools" (callable functions)
and a `pipe_function` decorator (alias: `tool`) that registers decorated functions into the
module-level registry. The Pipeline class loads the registry at
initialization and exposes registered tools via `get_tools()`.
"""

import inspect
import logging
from types import NoneType

from typing import (
    Any,
    Callable,
    Dict,
    Iterable,
    List,
    Optional,
    TypeVar,
    get_type_hints,
)

from pydantic import BaseModel

from pipe_function.nodes import AndOperator, Node, OrOperator, Pipe, SequenceOperator
from pipe_function.parser import Parser
from pipe_function.stages import Literal
from pipe_function.stream import Stream, is_stream_annotation, stream_element_type
from pipe_function.tokenizer import Tokenizer

_TOOL_REGISTRY: Dict[str, Dict[str, Any]] = {}

logger = logging.getLogger(__name__)

# Type variable representing the original function type so we can return it exactly
F = TypeVar("F", bound=Callable[..., Any])


def _extract_signature(
    func: Callable[..., Any], tool_name: str
) -> tuple[List[Dict[str, Any]], Any]:
    """Validate a tool function's signature and return (params, return_type).

    A function may take a data parameter and, optionally, a second "options"
    parameter. The data parameter must be annotated with a pydantic BaseModel
    subclass or a ``Stream[...]`` (a stream of models); the options parameter,
    when present, must be a plain BaseModel and declare a default value
    (options are never required and never a stream). A function with no
    parameters is allowed and acts as a data source/generator when used as the
    first segment of a pipe.

    Raises:
        ValueError: if the signature has more than two parameters, a
            parameter is missing an annotation, the data annotation is not a
            BaseModel or Stream, the options annotation is not a BaseModel,
            or the options parameter has no default.
    """
    try:
        hints = get_type_hints(func)
    except Exception:
        hints = getattr(func, "__annotations__", {}) or {}

    sig = inspect.signature(func)
    params = []

    if len(sig.parameters) > 2:
        raise ValueError("Function must have at most two parameters (data, options)")

    for index, (param_name, parameter) in enumerate(sig.parameters.items()):
        if parameter.annotation is inspect._empty:
            raise ValueError(
                f"Tool '{tool_name}' parameter '{param_name}' must have a type annotation"
            )

        ann = hints.get(param_name, None)
        is_stream = index == 0 and is_stream_annotation(ann)
        is_model = isinstance(ann, type) and issubclass(ann, BaseModel)
        is_none = ann is NoneType
        if not (is_stream or is_model or is_none):
            raise ValueError(
                f"Tool '{tool_name}' parameter '{param_name}' must be annotated with a "
                f"pydantic BaseModel subclass or a Stream[...] of one"
            )
        if index == 1 and parameter.default is inspect._empty:
            raise ValueError(
                f"Tool '{tool_name}' options parameter '{param_name}' must have a default (options are not required)"
            )
        default = None if parameter.default is inspect._empty else parameter.default
        params.append(
            {
                "name": param_name,
                "kind": parameter.kind.name,
                "default": default,
                "annotation": ann,
                "is_stream": is_stream,
                "element_type": stream_element_type(ann) if is_stream else None,
            }
        )

    # capture return annotation if present
    return params, hints.get("return", None)


def register_tool(
    func: F, name: Optional[str] = None, description: Optional[str] = None
) -> F:
    """Register a callable as a tool.

    Args:
        func (callable): function to register
        name (str|None): explicit name to register under (defaults to func.__name__)
        description (str|None): optional description metadata

    Returns:
        The original function (so decorator usage works).

    Raises:
        ValueError: if a tool with the same name is already registered, or if
            the function's parameter is not annotated with a pydantic model.
    """
    if name is None:
        name = getattr(func, "__name__", None)
    if not name:
        raise ValueError("Tool must have a name")
    if name in _TOOL_REGISTRY:
        raise ValueError(f"Tool with name '{name}' already registered")

    params, return_type = _extract_signature(func, name)

    _TOOL_REGISTRY[name] = {
        "func": func,
        "description": description,
        "params": params,
        "return_type": return_type,
    }
    return func


def pipe_func(
    _func: Callable[..., Any] | None = None,
    *,
    name: str | None = None,
    description: str | None = None,
) -> Callable[..., Any]:
    """Decorator to register a function as a pipeline function.

    Can be used as either:
        @pipe_func
        def f(...):
            ...

    or with arguments:
        @pipe_func(name="explicit", description="...")
        def f(...):
            ...
    """
    if _func is None:
        # decorator called with arguments
        def _inner(f: Callable[..., Any]) -> Callable[..., Any]:
            return register_tool(f, name=name, description=description)

        return _inner
    else:
        # decorator used without args
        return register_tool(_func, name=name, description=description)


def _resolved_hints(func: Callable[..., Any]) -> Dict[str, Any]:
    try:
        return get_type_hints(func)
    except Exception:
        return getattr(func, "__annotations__", {}) or {}


def _make_stream_decorator(
    assert_shape: Callable[[Callable[..., Any]], None],
) -> Callable[..., Any]:
    """Build a registering decorator that first asserts a stream-stage shape.

    Registration and execution are driven purely by annotations, so these
    decorators add no behavior beyond a clear, eager error when a function is
    tagged as a stream stage but doesn't have the matching signature.
    """

    def decorator(
        _func: Callable[..., Any] | None = None,
        *,
        name: str | None = None,
        description: str | None = None,
    ) -> Callable[..., Any]:
        def _inner(f: Callable[..., Any]) -> Callable[..., Any]:
            assert_shape(f)
            return register_tool(f, name=name, description=description)

        return _inner if _func is None else _inner(_func)

    return decorator


def _assert_returns_stream(func: Callable[..., Any]) -> None:
    if not is_stream_annotation(_resolved_hints(func).get("return")):
        raise ValueError(
            f"@stream_source '{getattr(func, '__name__', func)}' must return a Stream[...]"
        )


def _assert_takes_stream(func: Callable[..., Any]) -> None:
    params = list(inspect.signature(func).parameters)
    hints = _resolved_hints(func)
    if not params or not is_stream_annotation(hints.get(params[0])):
        raise ValueError(
            f"@stream_op '{getattr(func, '__name__', func)}' must take a Stream[...] as its first parameter"
        )


# Register a source stage that emits a stream, e.g. `getusers() -> Stream[User]`.
stream_source = _make_stream_decorator(_assert_returns_stream)

# Register a stream operator, e.g. `paginate(data: Stream[T], ...) -> Stream[T]`.
stream_op = _make_stream_decorator(_assert_takes_stream)


_JSON_SCALAR_TYPES = {
    str: "string",
    int: "integer",
    float: "number",
    bool: "boolean",
}


def _json_schema_for_type(annotation: Any) -> Dict[str, Any]:
    """Return a JSON Schema fragment describing a parameter or return type.

    Pydantic models are expanded via ``model_json_schema()``; common scalar
    types map to their JSON Schema equivalents. Anything else (including a
    missing annotation) becomes an unconstrained schema (``{}``).
    """
    if is_stream_annotation(annotation):
        element = stream_element_type(annotation)
        return {
            "type": "array",
            "items": _json_schema_for_type(element) if element else {},
        }
    if isinstance(annotation, type) and issubclass(annotation, BaseModel):
        return annotation.model_json_schema()
    if annotation is None or annotation is type(None):
        return {"type": "null"}
    if annotation in _JSON_SCALAR_TYPES:
        return {"type": _JSON_SCALAR_TYPES[annotation]}
    return {}


class Pipeline:
    """Simple pipeline that loads functions registered with @pipe_func.

    Attributes:
        _pipe_funcs (dict): mapping name -> callable
        _pipe_func_params (dict): mapping name -> param metadata (from `_extract_signature`)
        _descriptions (dict): mapping name -> description (or None)
        _return_types (dict): mapping name -> return annotation (or None)
    """

    def __init__(self, load_registry: bool = True) -> None:
        self.functions = []
        self._pipe_funcs = {}
        self._pipe_func_params = {}
        self._descriptions = {}
        self._return_types = {}
        self._parser = Parser(Tokenizer())

        if load_registry:
            for name, meta in _TOOL_REGISTRY.items():
                self._pipe_funcs[name] = meta["func"]
                self._pipe_func_params[name] = meta["params"]
                self._descriptions[name] = meta["description"]
                self._return_types[name] = meta["return_type"]
            self.functions = list(self._pipe_funcs.values())

    def register_function(
        self,
        func: Callable[..., Any],
        name: str | None = None,
        description: str | None = None,
    ) -> None:
        """Register a function directly on this Pipeline instance.

        This keeps compatibility with the previous simple API while also
        allowing tools to be registered under a name.
        """
        if name is None:
            name = getattr(func, "__name__", None)
        if not name:
            raise ValueError("Function must have a name")
        if name in self._pipe_funcs:
            raise ValueError(f"Tool with name '{name}' already registered on pipeline")

        params, return_type = _extract_signature(func, name)

        self._pipe_funcs[name] = func
        self._pipe_func_params[name] = params
        self._descriptions[name] = description
        self._return_types[name] = return_type
        self.functions.append(func)

    def get_pipe_funcs(self) -> dict[str, Callable[..., Any]]:
        """Return a mapping of registered tool names to callables."""
        return dict(self._pipe_funcs)

    def list_functions(self) -> list[dict[str, Any]]:
        """Return a list of registered functions as name/description pairs.

        Returns:
            list[dict]: one ``{"name": str, "description": str | None}`` entry
            per registered function, in registration order.
        """
        return [
            {"name": name, "description": self._descriptions.get(name)}
            for name in self._pipe_funcs
        ]

    def get_function_schemas(
        self, names: str | Iterable[str] | None = None
    ) -> List[Dict[str, Any]]:
        """Return LLM tool-call schemas for one or more registered functions.

        Each entry is an Anthropic-style tool definition: ``name``,
        ``description`` and an ``input_schema`` JSON Schema describing the
        function's parameters (its ``data`` model, plus the optional
        ``options`` model when present). A ``returns`` field carries the JSON
        Schema of the return type; drop it if your API rejects extra keys.

        Args:
            names: a single function name, an iterable of names, or None for
                all registered functions (in registration order).

        Returns:
            list[dict]: one JSON-serializable tool schema per requested name.

        Raises:
            ValueError: if any requested name is not registered.
        """
        if names is None:
            names = list(self._pipe_funcs)
        elif isinstance(names, str):
            names = [names]
        else:
            names = list(names)

        schemas = []
        for name in names:
            if name not in self._pipe_funcs:
                raise ValueError(f"No pipe function registered with name '{name}'")

            properties = {}
            required = []
            for index, param in enumerate(self._pipe_func_params[name]):
                properties[param["name"]] = _json_schema_for_type(param["annotation"])
                if index == 0:
                    required.append(param["name"])

            input_schema: Dict[str, Any] = {"type": "object", "properties": properties}
            if required:
                input_schema["required"] = required

            schemas.append(
                {
                    "name": name,
                    "description": self._descriptions.get(name) or "",
                    "input_schema": input_schema,
                    "returns": _json_schema_for_type(self._return_types.get(name)),
                }
            )
        return schemas

    async def run(self, pipe_str: str) -> Any:
        """Run a unix-pipe-style expression against the registered functions.

        Examples:
            `{a:1, b:2} | add | format {type:desc}`
            `generate {seed:5} | add | format {type:desc}`
            `getusers | filter {name:Tim} || getadmins`
            `seed | validate && seed | commit`
            `getusers ; getcourses`

        A pipe (`|`) chains stages by data flow: the first stage is either an
        object literal used as the initial input or a source function that
        generates it, and each stage's output becomes the next one's input.

        The control operators borrow the shell's meaning, with a raised
        exception standing in for a non-zero exit status. They separate whole
        pipes rather than stages, so data does not flow across them — the right
        side of `&&`, `||` or `;` starts a fresh pipe:

        * `a && b` runs `b` only if `a` succeeded. A failure in `a` propagates;
          `&&` guards `b`, it doesn't absorb `a`'s error.
        * `a || b` runs `b` only if `a` failed, absorbing `a`'s exception and
          logging it.
        * `a ; b` runs both regardless and returns a list `[a_result,
          b_result]` — every pipe's output surfaces, in order. A pipe that
          raises contributes its exception in place of a value (still logged),
          so neither its success nor its failure is hidden from the caller.

        For `&&` and `||` the value — and the failure — of the last pipe to run
        is the one that surfaces, matching a shell list's exit status. Failures
        absorbed by `||` are logged to this module's logger rather than
        returned, because in a shell a failed command's diagnostic went to
        stderr and was never part of the data path.

        Note that a stage returning a `Stream` has only been *constructed* by
        the time it's evaluated, so `||` and `;` see errors raised while
        building the stream, not errors raised later while the caller iterates
        it. Catching those would mean pulling an item to find out, which would
        cost the laziness streams exist to provide.

        Raises:
            ValueError: if the pipe string is empty, malformed, references an
                unregistered function, or passes options to a function that
                doesn't accept them.
        """
        return await self._eval(self._parser.parse(pipe_str))

    def serialize(self, value: Any) -> Any:
        """Serialize results of a pipeline.

        Args:
            value (Any): The value to serialize.
        """
        if isinstance(value, Stream):
            return [self.serialize(item) for item in value]
        if isinstance(value, BaseModel):
            return value.model_dump()
        return value

    async def _eval(self, node: Node) -> Any:
        """Evaluate one AST node."""
        if isinstance(node, Pipe):
            return await self._eval_pipe(node)
        if isinstance(node, AndOperator):
            return await self._eval_and(node)
        if isinstance(node, OrOperator):
            return await self._eval_or(node)
        if isinstance(node, SequenceOperator):
            return await self._eval_seq(node)
        raise TypeError(f"Unknown pipe expression node: {node!r}")

    async def _eval_pipe(self, node: Pipe) -> Any:
        """Run a `|` chain, threading each stage's output into the next.

        The chain fails as a unit: a raising stage leaves no model to hand
        downstream, so there is no shell-style "run the rest on short stdin".
        """
        stages = node.stages
        current_data: Optional[Dict[str, Any]] = None
        rest = stages

        if isinstance(stages[0], Literal):
            # First stage supplies the initial data directly.
            current_data = stages[0].value
            rest = stages[1:]

        result: Any = current_data
        for stage in rest:
            if isinstance(stage, Literal):
                raise ValueError(
                    "An object literal may only start a pipe, not follow a '|'"
                )
            result = await self._invoke(stage.name, current_data, stage.options)
            current_data = (
                result.model_dump() if isinstance(result, BaseModel) else result
            )

        return result

    async def _eval_and(self, node: AndOperator) -> Any:
        """Run `a && b`: `b` only runs if `a` didn't raise; `a`'s failure propagates."""
        await self._eval(node.left)
        return await self._eval(node.right)

    async def _eval_or(self, node: OrOperator) -> Any:
        """Run `a || b`: `b` only runs as a fallback if `a` raised."""
        try:
            return await self._eval(node.left)
        except Exception as exc:
            logger.warning("pipe failed, taking '||' fallback: %s", exc)
            return await self._eval(node.right)

    async def _eval_seq(self, node: SequenceOperator) -> Any:
        """Run `a ; b`, returning a list of every pipe's result.

        Unlike `&&`/`||`, `;` runs each pipe independently and surfaces them
        all: the return value is a list with one entry per pipe, in order. A
        pipe that raises contributes its exception in place of a value (still
        logged) rather than aborting the sequence, so a caller can inspect both
        the successes and the failures.
        """
        results: List[Any] = []
        for item in node.nodes:
            try:
                results.append(await self._eval(item))
            except Exception as exc:
                logger.warning("pipe failed, continuing past ';': %s", exc)
                results.append(exc)
        return results

    async def _invoke(
        self,
        name: str,
        data: Optional[Dict[str, Any]],
        options: Optional[Dict[str, Any]],
    ) -> Any:
        """Call a registered pipe function with the given data and options.

        `data` is the upstream data dict (or None for a source function with
        no input). It is validated into the function's first parameter model;
        a function with no parameters is treated as a data generator.

        A stage may be a plain function or an `async def`; its result is only
        awaited when it's actually awaitable, so both kinds run through the
        same call. A sync stage runs directly on the event loop, though — it
        is not offloaded to a thread — so blocking work (network calls, file
        I/O, `time.sleep`) inside a sync stage stalls every other coroutine
        until it returns. Give any stage that blocks its own `async def` (and
        `await` the underlying I/O, or wrap it with `asyncio.to_thread`)
        rather than doing blocking work in a sync one.
        """
        if name not in self._pipe_funcs:
            raise ValueError(f"No pipe function registered with name '{name}'")

        func = self._pipe_funcs[name]
        params = self._pipe_func_params[name]
        call_args = []

        if params:
            if params[0]["is_stream"]:
                # A stream stage receives the upstream Stream object untouched,
                # preserving laziness. Feeding it a single item is a mismatch.
                if not isinstance(data, Stream):
                    raise ValueError(
                        f"Pipe function '{name}' expects a stream but received non-stream input"
                    )
                call_args.append(data)
            else:
                if isinstance(data, Stream):
                    raise ValueError(
                        f"Pipe function '{name}' expects a single item but received a stream"
                    )
                data_model_cls = params[0]["annotation"]
                call_args.append(data_model_cls(**(data or {})))
        elif data is not None:
            raise ValueError(f"Pipe function '{name}' takes no data but received input")

        if len(params) > 1:
            options_param = params[1]
            if options is not None:
                call_args.append(options_param["annotation"](**options))
            else:
                # Options are optional; fall back to the parameter's default.
                call_args.append(options_param["default"])
        elif options is not None:
            raise ValueError(f"Pipe function '{name}' does not accept options")

        result = func(*call_args)
        if inspect.isawaitable(result):
            result = await result
        return result

import importlib
import logging
import sys
import types
from functools import partial

import pytest
from pydantic import BaseModel

from pipe_function import pipeline


class ToolInput(BaseModel):
    value: int = 0


class ToolOptions(BaseModel):
    factor: int = 1


def _reload_pipeline_module() -> types.ModuleType:
    """Helper to reload the pipeline module and return it with a fresh registry."""
    if "pipe_function.pipeline" in sys.modules:
        del sys.modules["pipe_function.pipeline"]
    return importlib.import_module("pipe_function.pipeline")


def test_register_tool_should_store_metadata_and_annotations_when_parameter_is_pydantic_model() -> (
    None
):
    # Arrange
    mod = _reload_pipeline_module()

    # Act
    @mod.register_tool
    def annotated(data: ToolInput) -> bool:
        return True

    # Assert
    assert "annotated" in mod._TOOL_REGISTRY
    entry = mod._TOOL_REGISTRY["annotated"]
    assert entry["func"] is annotated
    assert entry["description"] is None
    # params preserved and annotations are resolved
    assert any(
        p["name"] == "data" and p["annotation"] is ToolInput for p in entry["params"]
    )
    assert entry["return_type"] is bool


def test_register_tool_should_store_metadata_when_function_has_data_and_options_parameters() -> (
    None
):
    # Arrange
    mod = _reload_pipeline_module()

    # Act
    @mod.register_tool
    def with_options(
        data: ToolInput, options: ToolOptions = ToolOptions()
    ) -> ToolInput:
        return data

    # Assert
    entry = mod._TOOL_REGISTRY["with_options"]
    assert [p["name"] for p in entry["params"]] == ["data", "options"]
    assert entry["params"][0]["annotation"] is ToolInput
    assert entry["params"][1]["annotation"] is ToolOptions


def test_register_tool_should_raise_when_options_parameter_has_no_default() -> None:
    # Arrange
    mod = _reload_pipeline_module()

    def with_required_options(data: ToolInput, options: ToolOptions) -> ToolInput:
        return data

    # Act / Assert
    with pytest.raises(ValueError) as exc:
        mod.register_tool(with_required_options)
    assert "options parameter" in str(exc.value)
    assert "must have a default" in str(exc.value)


def test_register_tool_should_raise_when_function_has_more_than_two_parameters() -> (
    None
):
    # Arrange
    mod = _reload_pipeline_module()

    def three_params(a: ToolInput, b: ToolOptions, c: ToolInput) -> bool:
        return True

    # Act / Assert
    with pytest.raises(ValueError) as exc:
        mod.register_tool(three_params)
    assert "at most two parameters" in str(exc.value)


def test_register_tool_should_raise_when_parameter_missing_annotation() -> None:
    # Arrange
    mod = _reload_pipeline_module()

    # Intentionally left unannotated: this fixture exercises register_tool's
    # runtime check for missing type annotations, so typing `x` would defeat
    # the test's purpose.
    def no_annot(x):
        return x

    # Act / Assert
    with pytest.raises(ValueError) as exc:
        mod.register_tool(no_annot)
    assert "must have a type annotation" in str(exc.value)


def test_register_tool_should_raise_when_parameter_is_not_pydantic_model() -> None:
    # Arrange
    mod = _reload_pipeline_module()

    def plain_int(x: int) -> int:
        return x

    # Act / Assert
    with pytest.raises(ValueError) as exc:
        mod.register_tool(plain_int)
    assert "pydantic BaseModel" in str(exc.value)


def test_pipe_func_with_name_arg_should_register_under_explicit_name() -> None:
    # Arrange
    mod = _reload_pipeline_module()

    # Act
    @mod.pipe_func(name="explicit", description="desc")
    def foo(data: ToolInput) -> int:
        return data.value + 1

    # Assert
    assert "explicit" in mod._TOOL_REGISTRY
    entry = mod._TOOL_REGISTRY["explicit"]
    assert entry["func"] is foo
    assert entry["description"] == "desc"


def test_pipe_func_decorator_without_args_should_register() -> None:
    # Arrange
    mod = _reload_pipeline_module()

    # Act
    @mod.pipe_func
    def bar(data: ToolInput) -> ToolInput:
        return data

    # Assert
    assert "bar" in mod._TOOL_REGISTRY
    assert mod._TOOL_REGISTRY["bar"]["func"] is bar


def test_register_tool_should_raise_on_duplicate_registration() -> None:
    # Arrange
    mod = _reload_pipeline_module()

    # Act
    @mod.register_tool
    async def first(data: ToolInput) -> int:
        return data.value

    # Attempt to register another under the same name
    async def second(data: ToolInput) -> int:
        return data.value * 2

    with pytest.raises(ValueError) as exc:
        mod.register_tool(second, name="first")
    assert "already registered" in str(exc.value)


def test_list_functions_should_return_names_and_descriptions_when_registered_on_instance() -> (
    None
):
    # Arrange
    p = pipeline.Pipeline(load_registry=False)

    async def described(data: ToolInput) -> int:
        return data.value

    async def undescribed(data: ToolInput) -> int:
        return data.value

    # Act
    p.register_function(described, name="described", description="does a thing")
    p.register_function(undescribed, name="undescribed")

    # Assert
    assert p.list_functions() == [
        {"name": "described", "description": "does a thing"},
        {"name": "undescribed", "description": None},
    ]


def test_list_functions_should_include_descriptions_from_registry_when_loaded() -> None:
    # Arrange
    mod = _reload_pipeline_module()

    @mod.pipe_func(description="adds numbers")
    async def add(data: ToolInput) -> ToolInput:
        return data

    # Act
    p = mod.Pipeline()

    # Assert
    assert {"name": "add", "description": "adds numbers"} in p.list_functions()


def test_get_function_schemas_should_return_tool_definition_when_name_given() -> None:
    # Arrange
    class AddInput(BaseModel):
        a: int
        b: int

    class AddResult(BaseModel):
        result: int

    p = pipeline.Pipeline(load_registry=False)

    async def add(data: AddInput) -> AddResult:
        return AddResult(result=data.a + data.b)

    p.register_function(add, description="adds two numbers")

    # Act
    schemas = p.get_function_schemas("add")

    # Assert
    assert len(schemas) == 1
    schema = schemas[0]
    assert schema["name"] == "add"
    assert schema["description"] == "adds two numbers"
    assert schema["input_schema"]["type"] == "object"
    assert "data" in schema["input_schema"]["properties"]
    assert schema["input_schema"]["required"] == ["data"]
    # data model schema is expanded from the pydantic model
    assert set(schema["input_schema"]["properties"]["data"]["properties"]) == {"a", "b"}
    # return type schema comes from the AddResult model
    assert set(schema["returns"]["properties"]) == {"result"}


def test_get_function_schemas_should_mark_options_optional_when_present() -> None:
    # Arrange
    class Data(BaseModel):
        x: int

    class Options(BaseModel):
        verbose: bool = False

    p = pipeline.Pipeline(load_registry=False)

    def op(data: Data, options: Options = Options()) -> Data:
        return data

    p.register_function(op)

    # Act
    schema = p.get_function_schemas("op")[0]

    # Assert - both params exposed, but only data is required
    assert set(schema["input_schema"]["properties"]) == {"data", "options"}
    assert schema["input_schema"]["required"] == ["data"]


def test_get_function_schemas_should_return_all_when_no_names_given() -> None:
    # Arrange
    class Data(BaseModel):
        x: int

    p = pipeline.Pipeline(load_registry=False)

    def one(data: Data) -> Data:
        return data

    def two(data: Data) -> Data:
        return data

    p.register_function(one)
    p.register_function(two)

    # Act
    schemas = p.get_function_schemas()

    # Assert
    assert [s["name"] for s in schemas] == ["one", "two"]


def test_get_function_schemas_should_raise_when_name_not_registered() -> None:
    # Arrange
    p = pipeline.Pipeline(load_registry=False)

    # Act / Assert
    with pytest.raises(ValueError) as exc:
        p.get_function_schemas("missing")
    assert "No pipe function registered" in str(exc.value)


def test_register_function_on_pipeline_instance_should_add_tool_and_prevent_duplicates() -> (
    None
):
    # Arrange
    p = pipeline.Pipeline(load_registry=False)

    def fn(data: ToolInput) -> int:
        return data.value + 5

    # Act
    p.register_function(fn)

    # Assert
    tools = p.get_pipe_funcs()
    assert "fn" in tools
    assert tools["fn"] is fn

    # Duplicate registration should fail
    with pytest.raises(ValueError):
        p.register_function(fn)


def test_register_function_should_raise_when_parameter_is_not_pydantic_model() -> None:
    # Arrange
    p = pipeline.Pipeline(load_registry=False)

    def fn(x: int) -> int:
        return x + 5

    # Act / Assert
    with pytest.raises(ValueError) as exc:
        p.register_function(fn)
    assert "pydantic BaseModel" in str(exc.value)


class AddInput(BaseModel):
    a: int
    b: int


class AddResult(BaseModel):
    result: int


class FormatOptions(BaseModel):
    type: str = "plain"


def _create_math_pipeline() -> pipeline.Pipeline:
    p = pipeline.Pipeline(load_registry=False)

    def add(data: AddInput) -> AddResult:
        return AddResult(result=data.a + data.b)

    def format_result(data: AddResult, options: FormatOptions = FormatOptions()) -> str:
        if options.type == "desc":
            return f"the result is {data.result}"
        return str(data.result)

    p.register_function(add)
    p.register_function(format_result, name="format")
    return p


@pytest.mark.asyncio
async def test_run_should_chain_functions_when_pipe_string_has_no_options() -> None:
    # Arrange
    p = _create_math_pipeline()

    # Act
    result = await p.run("{a:1, b:2} | add | format")

    # Assert
    assert result == "3"


@pytest.mark.asyncio
async def test_run_should_pass_options_when_segment_has_object_literal() -> None:
    # Arrange
    p = _create_math_pipeline()

    # Act
    result = await p.run("{a:1, b:2} | add | format {type:desc}")

    # Assert
    assert result == "the result is 3"


@pytest.mark.asyncio
async def test_run_should_generate_data_when_first_segment_is_a_source_function() -> (
    None
):
    # Arrange
    p = pipeline.Pipeline(load_registry=False)

    def source() -> AddInput:
        return AddInput(a=1, b=2)

    def add(data: AddInput) -> AddResult:
        return AddResult(result=data.a + data.b)

    p.register_function(source)
    p.register_function(add)

    # Act
    result = await p.run("source | add")

    # Assert
    assert result == AddResult(result=3)


@pytest.mark.asyncio
async def test_run_should_pass_options_to_source_function_when_first_segment_has_literal() -> (
    None
):
    # Arrange
    class SeedOptions(BaseModel):
        seed: int = 0

    class Empty(BaseModel):
        pass

    p = pipeline.Pipeline(load_registry=False)

    def generate(data: Empty, options: SeedOptions = SeedOptions()) -> AddInput:
        return AddInput(a=options.seed, b=options.seed + 1)

    def add(data: AddInput) -> AddResult:
        return AddResult(result=data.a + data.b)

    p.register_function(generate)
    p.register_function(add)

    # Act
    result = await p.run("generate {seed:5} | add")

    # Assert
    assert result == AddResult(result=11)


@pytest.mark.asyncio
async def test_run_should_use_parameter_default_when_options_omitted() -> None:
    # Arrange
    p = pipeline.Pipeline(load_registry=False)

    def add(data: AddInput) -> AddResult:
        return AddResult(result=data.a + data.b)

    def format_result(
        data: AddResult, options: FormatOptions = FormatOptions(type="desc")
    ) -> str:
        if options.type == "desc":
            return f"the result is {data.result}"
        return str(data.result)

    p.register_function(add)
    p.register_function(format_result, name="format")

    # Act - no options literal, so the parameter's own default should apply
    result = await p.run("{a:1, b:2} | add | format")

    # Assert
    assert result == "the result is 3"


@pytest.mark.asyncio
async def test_run_should_raise_when_function_is_not_registered() -> None:
    # Arrange
    p = _create_math_pipeline()

    # Act / Assert
    with pytest.raises(ValueError) as exc:
        await p.run("{a:1, b:2} | missing")
    assert "No pipe function registered" in str(exc.value)


@pytest.mark.asyncio
async def test_run_should_raise_when_options_passed_to_function_without_options_param() -> (
    None
):
    # Arrange
    p = _create_math_pipeline()

    # Act / Assert
    with pytest.raises(ValueError) as exc:
        await p.run("{a:1, b:2} | add {factor:2} | format")
    assert "does not accept options" in str(exc.value)


def test_register_function_should_raise_when_function_has_no_name() -> None:
    # Arrange
    p = pipeline.Pipeline(load_registry=False)
    # create a callable without a __name__ attribute (partial has no __name__)
    call = partial(lambda x: x, 1)

    # Act / Assert
    with pytest.raises(ValueError) as exc:
        p.register_function(call)
    assert "must have a name" in str(exc.value)


class Name(BaseModel):
    name: str = ""


def _create_control_flow_pipeline() -> tuple[pipeline.Pipeline, list[str]]:
    """A pipeline of sources that record when they run, one of which raises."""
    calls: list[str] = []
    p = pipeline.Pipeline(load_registry=False)

    def ok() -> Name:
        calls.append("ok")
        return Name(name="ok")

    def other() -> Name:
        calls.append("other")
        return Name(name="other")

    def boom() -> Name:
        calls.append("boom")
        raise RuntimeError("stage exploded")

    p.register_function(ok)
    p.register_function(other)
    p.register_function(boom)
    return p, calls


@pytest.mark.asyncio
async def test_run_should_run_right_side_when_and_left_side_succeeds() -> None:
    # Arrange
    p, calls = _create_control_flow_pipeline()

    # Act
    result = await p.run("ok && other")

    # Assert
    assert calls == ["ok", "other"]
    assert result == Name(name="other")


@pytest.mark.asyncio
async def test_run_should_skip_right_side_and_propagate_when_and_left_side_fails() -> (
    None
):
    # Arrange
    p, calls = _create_control_flow_pipeline()

    # Act / Assert: `&&` guards the right side but does not absorb the left's
    # failure, just as `false && b` still exits non-zero.
    with pytest.raises(RuntimeError, match="stage exploded"):
        await p.run("boom && other")
    assert calls == ["boom"]


@pytest.mark.asyncio
async def test_run_should_skip_right_side_when_or_left_side_succeeds() -> None:
    # Arrange
    p, calls = _create_control_flow_pipeline()

    # Act
    result = await p.run("ok || other")

    # Assert
    assert calls == ["ok"]
    assert result == Name(name="ok")


@pytest.mark.asyncio
async def test_run_should_run_right_side_when_or_left_side_fails() -> None:
    # Arrange
    p, calls = _create_control_flow_pipeline()

    # Act
    result = await p.run("boom || other")

    # Assert
    assert calls == ["boom", "other"]
    assert result == Name(name="other")


@pytest.mark.asyncio
async def test_run_should_log_absorbed_failure_when_or_takes_the_fallback(
    caplog: pytest.LogCaptureFixture,
) -> None:
    # Arrange
    p, _ = _create_control_flow_pipeline()

    # Act: the diagnostic survives on the log the way a failed command's stderr
    # survives in a shell, even though the status is absorbed.
    with caplog.at_level(logging.WARNING, logger="pipe_function.pipeline"):
        await p.run("boom || other")

    # Assert
    assert "stage exploded" in caplog.text


@pytest.mark.asyncio
async def test_run_should_propagate_when_both_sides_of_or_fail() -> None:
    # Arrange
    p, _ = _create_control_flow_pipeline()

    # Act / Assert: the last pipe to run decides the outcome
    with pytest.raises(RuntimeError, match="stage exploded"):
        await p.run("boom || boom")


@pytest.mark.asyncio
async def test_run_should_return_all_results_with_error_in_place_when_semicolon_left_side_fails() -> (
    None
):
    # Arrange
    p, calls = _create_control_flow_pipeline()

    # Act
    result = await p.run("boom ; other")

    # Assert: both pipes run; `;` returns a list with the failing pipe's
    # exception in place of a value, followed by the successful pipe's output.
    assert calls == ["boom", "other"]
    assert isinstance(result, list)
    assert isinstance(result[0], RuntimeError)
    assert str(result[0]) == "stage exploded"
    assert result[1] == Name(name="other")


@pytest.mark.asyncio
async def test_run_should_log_discarded_failure_when_semicolon_left_side_fails(
    caplog: pytest.LogCaptureFixture,
) -> None:
    # Arrange
    p, _ = _create_control_flow_pipeline()

    # Act
    with caplog.at_level(logging.WARNING, logger="pipe_function.pipeline"):
        await p.run("boom ; other")

    # Assert
    assert "stage exploded" in caplog.text


@pytest.mark.asyncio
async def test_run_should_capture_rather_than_propagate_when_semicolon_last_pipe_fails() -> (
    None
):
    # Arrange
    p, calls = _create_control_flow_pipeline()

    # Act: `;` runs every pipe and surfaces each result, so a failure in the
    # last pipe is captured in the returned list rather than propagated.
    result = await p.run("ok ; boom")

    # Assert
    assert calls == ["ok", "boom"]
    assert result[0] == Name(name="ok")
    assert isinstance(result[1], RuntimeError)
    assert str(result[1]) == "stage exploded"


@pytest.mark.asyncio
async def test_run_should_not_flow_data_across_control_operators() -> None:
    # Arrange
    p, _ = _create_control_flow_pipeline()

    # Act: `ok` produces a model, but `;` starts a fresh pipe, so `other` (a
    # source taking no data) must not receive it. If data leaked across the
    # `;`, `_invoke` would reject it with "takes no data but received input".
    result = await p.run("ok ; other")

    # Assert: each pipe ran on its own fresh input and both results surface.
    assert result == [Name(name="ok"), Name(name="other")]


@pytest.mark.asyncio
async def test_run_should_fail_whole_chain_when_a_middle_pipe_stage_raises() -> None:
    # Arrange
    p = pipeline.Pipeline(load_registry=False)
    reached = []

    def start() -> AddInput:
        return AddInput(a=1, b=2)

    def explode(data: AddInput) -> AddInput:
        raise RuntimeError("middle exploded")

    def downstream(data: AddInput) -> AddResult:
        reached.append("downstream")
        return AddResult(result=0)

    p.register_function(start)
    p.register_function(explode)
    p.register_function(downstream)

    # Act / Assert: a pipe is implicitly pipefail — a raising stage leaves no
    # model to hand downstream, so nothing after it runs.
    with pytest.raises(RuntimeError, match="middle exploded"):
        await p.run("start | explode | downstream")
    assert reached == []

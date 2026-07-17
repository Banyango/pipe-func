import importlib
import sys
from functools import partial

import pytest
from pydantic import BaseModel

from pipe_func import pipeline


class ToolInput(BaseModel):
    value: int = 0


class ToolOptions(BaseModel):
    factor: int = 1


def _reload_pipeline_module():
    """Helper to reload the pipeline module and return it with a fresh registry."""
    if 'pipe_func.pipeline' in sys.modules:
        del sys.modules['pipe_func.pipeline']
    return importlib.import_module('pipe_func.pipeline')


def test_register_tool_should_store_metadata_and_annotations_when_parameter_is_pydantic_model():
    # Arrange
    mod = _reload_pipeline_module()

    # Act
    @mod.register_tool
    def annotated(data: ToolInput) -> bool:
        return True

    # Assert
    assert 'annotated' in mod._TOOL_REGISTRY
    entry = mod._TOOL_REGISTRY['annotated']
    assert entry['func'] is annotated
    assert entry['description'] is None
    # params preserved and annotations are resolved
    assert any(p['name'] == 'data' and p['annotation'] is ToolInput for p in entry['params'])
    assert entry['return_type'] is bool


def test_register_tool_should_store_metadata_when_function_has_data_and_options_parameters():
    # Arrange
    mod = _reload_pipeline_module()

    # Act
    @mod.register_tool
    def with_options(data: ToolInput, options: ToolOptions = ToolOptions()) -> ToolInput:
        return data

    # Assert
    entry = mod._TOOL_REGISTRY['with_options']
    assert [p['name'] for p in entry['params']] == ['data', 'options']
    assert entry['params'][0]['annotation'] is ToolInput
    assert entry['params'][1]['annotation'] is ToolOptions


def test_register_tool_should_raise_when_options_parameter_has_no_default():
    # Arrange
    mod = _reload_pipeline_module()

    def with_required_options(data: ToolInput, options: ToolOptions) -> ToolInput:
        return data

    # Act / Assert
    with pytest.raises(ValueError) as exc:
        mod.register_tool(with_required_options)
    assert "options parameter" in str(exc.value)
    assert "must have a default" in str(exc.value)


def test_register_tool_should_raise_when_function_has_more_than_two_parameters():
    # Arrange
    mod = _reload_pipeline_module()

    def three_params(a: ToolInput, b: ToolOptions, c: ToolInput) -> bool:
        return True

    # Act / Assert
    with pytest.raises(ValueError) as exc:
        mod.register_tool(three_params)
    assert "at most two parameters" in str(exc.value)


def test_register_tool_should_raise_when_parameter_missing_annotation():
    # Arrange
    mod = _reload_pipeline_module()

    def no_annot(x):
        return x

    # Act / Assert
    with pytest.raises(ValueError) as exc:
        mod.register_tool(no_annot)
    assert "must have a type annotation" in str(exc.value)


def test_register_tool_should_raise_when_parameter_is_not_pydantic_model():
    # Arrange
    mod = _reload_pipeline_module()

    def plain_int(x: int) -> int:
        return x

    # Act / Assert
    with pytest.raises(ValueError) as exc:
        mod.register_tool(plain_int)
    assert "pydantic BaseModel" in str(exc.value)


def test_pipe_func_with_name_arg_should_register_under_explicit_name():
    # Arrange
    mod = _reload_pipeline_module()

    # Act
    @mod.pipe_func(name='explicit', description='desc')
    def foo(data: ToolInput) -> int:
        return data.value + 1

    # Assert
    assert 'explicit' in mod._TOOL_REGISTRY
    entry = mod._TOOL_REGISTRY['explicit']
    assert entry['func'] is foo
    assert entry['description'] == 'desc'


def test_pipe_func_decorator_without_args_should_register():
    # Arrange
    mod = _reload_pipeline_module()

    # Act
    @mod.pipe_func
    def bar(data: ToolInput) -> ToolInput:
        return data

    # Assert
    assert 'bar' in mod._TOOL_REGISTRY
    assert mod._TOOL_REGISTRY['bar']['func'] is bar


def test_register_tool_should_raise_on_duplicate_registration():
    # Arrange
    mod = _reload_pipeline_module()

    # Act
    @mod.register_tool
    def first(data: ToolInput) -> int:
        return data.value

    # Attempt to register another under the same name
    def second(data: ToolInput) -> int:
        return data.value * 2

    with pytest.raises(ValueError) as exc:
        mod.register_tool(second, name='first')
    assert "already registered" in str(exc.value)


def test_list_functions_should_return_names_and_descriptions_when_registered_on_instance():
    # Arrange
    p = pipeline.Pipeline(load_registry=False)

    def described(data: ToolInput) -> int:
        return data.value

    def undescribed(data: ToolInput) -> int:
        return data.value

    # Act
    p.register_function(described, name="described", description="does a thing")
    p.register_function(undescribed, name="undescribed")

    # Assert
    assert p.list_functions() == [
        {"name": "described", "description": "does a thing"},
        {"name": "undescribed", "description": None},
    ]


def test_list_functions_should_include_descriptions_from_registry_when_loaded():
    # Arrange
    mod = _reload_pipeline_module()

    @mod.pipe_func(description="adds numbers")
    def add(data: ToolInput) -> ToolInput:
        return data

    # Act
    p = mod.Pipeline()

    # Assert
    assert {"name": "add", "description": "adds numbers"} in p.list_functions()


def test_get_function_schemas_should_return_tool_definition_when_name_given():
    # Arrange
    class AddInput(BaseModel):
        a: int
        b: int

    class AddResult(BaseModel):
        result: int

    p = pipeline.Pipeline(load_registry=False)

    def add(data: AddInput) -> AddResult:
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


def test_get_function_schemas_should_mark_options_optional_when_present():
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


def test_get_function_schemas_should_return_all_when_no_names_given():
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


def test_get_function_schemas_should_raise_when_name_not_registered():
    # Arrange
    p = pipeline.Pipeline(load_registry=False)

    # Act / Assert
    with pytest.raises(ValueError) as exc:
        p.get_function_schemas("missing")
    assert "No pipe function registered" in str(exc.value)


def test_register_function_on_pipeline_instance_should_add_tool_and_prevent_duplicates():
    # Arrange
    p = pipeline.Pipeline(load_registry=False)

    def fn(data: ToolInput) -> int:
        return data.value + 5

    # Act
    p.register_function(fn)

    # Assert
    tools = p.get_pipe_funcs()
    assert 'fn' in tools
    assert tools['fn'] is fn

    # Duplicate registration should fail
    with pytest.raises(ValueError):
        p.register_function(fn)


def test_register_function_should_raise_when_parameter_is_not_pydantic_model():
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


def test_run_should_chain_functions_when_pipe_string_has_no_options():
    # Arrange
    p = _create_math_pipeline()

    # Act
    result = p.run("{a:1, b:2} | add | format")

    # Assert
    assert result == "3"


def test_run_should_pass_options_when_segment_has_object_literal():
    # Arrange
    p = _create_math_pipeline()

    # Act
    result = p.run("{a:1, b:2} | add | format {type:desc}")

    # Assert
    assert result == "the result is 3"


def test_run_should_generate_data_when_first_segment_is_a_source_function():
    # Arrange
    p = pipeline.Pipeline(load_registry=False)

    def source() -> AddInput:
        return AddInput(a=1, b=2)

    def add(data: AddInput) -> AddResult:
        return AddResult(result=data.a + data.b)

    p.register_function(source)
    p.register_function(add)

    # Act
    result = p.run("source | add")

    # Assert
    assert result == AddResult(result=3)


def test_run_should_pass_options_to_source_function_when_first_segment_has_literal():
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
    result = p.run("generate {seed:5} | add")

    # Assert
    assert result == AddResult(result=11)


def test_run_should_use_parameter_default_when_options_omitted():
    # Arrange
    p = pipeline.Pipeline(load_registry=False)

    def add(data: AddInput) -> AddResult:
        return AddResult(result=data.a + data.b)

    def format_result(data: AddResult, options: FormatOptions = FormatOptions(type="desc")) -> str:
        if options.type == "desc":
            return f"the result is {data.result}"
        return str(data.result)

    p.register_function(add)
    p.register_function(format_result, name="format")

    # Act - no options literal, so the parameter's own default should apply
    result = p.run("{a:1, b:2} | add | format")

    # Assert
    assert result == "the result is 3"


def test_run_should_raise_when_function_is_not_registered():
    # Arrange
    p = _create_math_pipeline()

    # Act / Assert
    with pytest.raises(ValueError) as exc:
        p.run("{a:1, b:2} | missing")
    assert "No pipe function registered" in str(exc.value)


def test_run_should_raise_when_options_passed_to_function_without_options_param():
    # Arrange
    p = _create_math_pipeline()

    # Act / Assert
    with pytest.raises(ValueError) as exc:
        p.run("{a:1, b:2} | add {factor:2} | format")
    assert "does not accept options" in str(exc.value)


def test_register_function_should_raise_when_function_has_no_name():
    # Arrange
    p = pipeline.Pipeline(load_registry=False)
    # create a callable without a __name__ attribute (partial has no __name__)
    call = partial(lambda x: x, 1)

    # Act / Assert
    with pytest.raises(ValueError) as exc:
        p.register_function(call)
    assert "must have a name" in str(exc.value)

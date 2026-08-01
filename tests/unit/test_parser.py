import pytest

from pipe_function.nodes import AndOperator, OrOperator, Pipe, SequenceOperator
from pipe_function.parser import Parser
from pipe_function.stages import Call, Literal
from pipe_function.tokenizer import Tokenizer


def _create_parser() -> Parser:
    return Parser(Tokenizer())


def test_parse_should_return_single_pipe_when_expression_has_only_stages() -> None:
    # Arrange
    expression = "{a:1, b:2} | add | format {type:desc}"
    parser = _create_parser()

    # Act
    node = parser.parse(expression)

    # Assert
    assert node == Pipe(
        [
            Literal({"a": 1, "b": 2}),
            Call("add", None),
            Call("format", {"type": "desc"}),
        ]
    )


def test_parse_should_treat_leading_call_as_source_when_expression_starts_without_literal() -> (
    None
):
    # Arrange
    expression = "getusers | paginate {page:2}"
    parser = _create_parser()

    # Act
    node = parser.parse(expression)

    # Assert
    assert node == Pipe([Call("getusers", None), Call("paginate", {"page": 2})])


def test_parse_should_bind_pipe_tighter_than_and_when_both_are_present() -> None:
    # Arrange
    expression = "a | b && c | d"
    parser = _create_parser()

    # Act
    node = parser.parse(expression)

    # Assert: `(a | b) && (c | d)`, not `a | (b && c) | d`
    assert node == AndOperator(
        Pipe([Call("a", None), Call("b", None)]),
        Pipe([Call("c", None), Call("d", None)]),
    )


def test_parse_should_bind_and_tighter_than_semicolon_when_both_are_present() -> None:
    # Arrange
    expression = "a && b ; c"
    parser = _create_parser()

    # Act
    node = parser.parse(expression)

    # Assert: `(a && b) ; c`
    assert node == SequenceOperator(
        [
            AndOperator(Pipe([Call("a", None)]), Pipe([Call("b", None)])),
            Pipe([Call("c", None)]),
        ]
    )


def test_parse_should_associate_left_when_and_and_or_have_equal_precedence() -> None:
    # Arrange
    expression = "a || b && c"
    parser = _create_parser()

    # Act
    node = parser.parse(expression)

    # Assert: `(a || b) && c`
    assert node == AndOperator(
        OrOperator(Pipe([Call("a", None)]), Pipe([Call("b", None)])),
        Pipe([Call("c", None)]),
    )


def test_parse_should_flatten_nodes_when_expression_has_multiple_semicolons() -> None:
    # Arrange
    expression = "a ; b ; c"
    parser = _create_parser()

    # Act
    node = parser.parse(expression)

    # Assert
    assert node == SequenceOperator(
        [Pipe([Call("a", None)]), Pipe([Call("b", None)]), Pipe([Call("c", None)])]
    )


def test_parse_should_ignore_trailing_semicolon_when_expression_ends_with_one() -> None:
    # Arrange
    expression = "getusers ;"
    parser = _create_parser()

    # Act
    node = parser.parse(expression)

    # Assert: a shell treats `a ;` as just `a`
    assert node == Pipe([Call("getusers", None)])


def test_parse_should_keep_pipe_in_one_stage_when_it_appears_inside_an_object_literal() -> (
    None
):
    # Arrange: the old split('|') implementation broke this expression apart
    expression = "filter {name:a|b}"
    parser = _create_parser()

    # Act
    node = parser.parse(expression)

    # Assert
    assert node == Pipe([Call("filter", {"name": "a|b"})])


def test_parse_should_keep_operators_in_one_stage_when_they_appear_inside_a_quoted_string() -> (
    None
):
    # Arrange
    expression = "filter {name:'Tim && Bob ; Ada'}"
    parser = _create_parser()

    # Act
    node = parser.parse(expression)

    # Assert
    assert node == Pipe([Call("filter", {"name": "Tim && Bob ; Ada"})])


def test_parse_should_keep_value_intact_when_object_literal_value_contains_a_comma() -> (
    None
):
    # Arrange
    expression = "filter {name:'Tim, Jr', age:30}"
    parser = _create_parser()

    # Act
    node = parser.parse(expression)

    # Assert
    assert node == Pipe([Call("filter", {"name": "Tim, Jr", "age": 30})])


def test_parse_should_raise_when_expression_is_empty() -> None:
    # Arrange
    expression = "   "
    parser = _create_parser()

    # Act / Assert
    with pytest.raises(ValueError, match="must not be empty"):
        parser.parse(expression)


def test_parse_should_raise_when_a_stage_is_missing_between_operators() -> None:
    # Arrange
    expression = "getusers | | paginate"
    parser = _create_parser()

    # Act / Assert
    with pytest.raises(ValueError, match="Empty stage"):
        parser.parse(expression)

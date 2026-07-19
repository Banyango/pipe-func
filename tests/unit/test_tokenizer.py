import pytest

from pipe_function.tokenizer import Tokenizer


def _create_tokenizer() -> Tokenizer:
    return Tokenizer()


def test_tokenize_should_alternate_segment_and_op_when_expression_has_operators() -> (
    None
):
    # Arrange
    expression = "a | b"
    tokenizer = _create_tokenizer()

    # Act
    tokens = tokenizer.tokenize(expression)

    # Assert
    assert tokens == [("segment", "a "), ("op", "|"), ("segment", " b")]


def test_tokenize_should_return_one_segment_when_expression_has_no_operators() -> None:
    # Arrange
    expression = "getusers"
    tokenizer = _create_tokenizer()

    # Act
    tokens = tokenizer.tokenize(expression)

    # Assert
    assert tokens == [("segment", "getusers")]


def test_tokenize_should_match_or_before_pipe_when_double_pipe_is_present() -> None:
    # Arrange: longest-first, so `||` must not tokenize as two `|` ops
    expression = "a || b"
    tokenizer = _create_tokenizer()

    # Act
    tokens = tokenizer.tokenize(expression)

    # Assert
    assert tokens == [("segment", "a "), ("op", "||"), ("segment", " b")]


def test_tokenize_should_match_and_before_ampersand_when_double_ampersand_is_present() -> (
    None
):
    # Arrange: `&&` must be matched before the bare `&` rejection fires
    expression = "a && b"
    tokenizer = _create_tokenizer()

    # Act
    tokens = tokenizer.tokenize(expression)

    # Assert
    assert tokens == [("segment", "a "), ("op", "&&"), ("segment", " b")]


def test_tokenize_should_keep_pipe_in_segment_when_inside_braces() -> None:
    # Arrange
    expression = "filter {name:a|b}"
    tokenizer = _create_tokenizer()

    # Act
    tokens = tokenizer.tokenize(expression)

    # Assert
    assert tokens == [("segment", "filter {name:a|b}")]


def test_tokenize_should_keep_operators_in_segment_when_inside_a_quoted_string() -> (
    None
):
    # Arrange
    expression = "filter {name:'Tim && Bob ; Ada'}"
    tokenizer = _create_tokenizer()

    # Act
    tokens = tokenizer.tokenize(expression)

    # Assert
    assert tokens == [("segment", "filter {name:'Tim && Bob ; Ada'}")]


def test_tokenize_should_raise_with_guidance_when_expression_uses_background_ampersand() -> (
    None
):
    # Arrange
    expression = "getusers & getcourses"
    tokenizer = _create_tokenizer()

    # Act / Assert
    with pytest.raises(ValueError, match="Background '&' is not supported"):
        tokenizer.tokenize(expression)


def test_tokenize_should_raise_when_opening_brace_is_unbalanced() -> None:
    # Arrange
    expression = "filter {name:Tim"
    tokenizer = _create_tokenizer()

    # Act / Assert
    with pytest.raises(ValueError, match="Unbalanced"):
        tokenizer.tokenize(expression)


def test_tokenize_should_raise_when_closing_brace_is_unbalanced() -> None:
    # Arrange
    expression = "filter name:Tim}"
    tokenizer = _create_tokenizer()

    # Act / Assert
    with pytest.raises(ValueError, match="Unbalanced"):
        tokenizer.tokenize(expression)


def test_tokenize_should_raise_when_a_quoted_string_is_unterminated() -> None:
    # Arrange
    expression = "filter {name:'Tim}"
    tokenizer = _create_tokenizer()

    # Act / Assert
    with pytest.raises(ValueError, match="Unterminated"):
        tokenizer.tokenize(expression)

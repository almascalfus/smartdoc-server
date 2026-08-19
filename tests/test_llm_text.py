from backend.services.llm_text import parse_line_list


def test_parse_line_list_drops_blank_lines():
    assert parse_line_list("one\n\n\ntwo\n", 5) == ["one", "two"]


def test_parse_line_list_strips_numbering_and_bullets():
    text = "1. First question?\n- Second question?\n* Third question?"
    assert parse_line_list(text, 5) == [
        "First question?",
        "Second question?",
        "Third question?",
    ]


def test_parse_line_list_caps_at_max_items():
    text = "\n".join(f"question {i}" for i in range(10))
    assert parse_line_list(text, 3) == ["question 0", "question 1", "question 2"]


def test_parse_line_list_empty_text_returns_empty_list():
    assert parse_line_list("", 3) == []


def test_parse_line_list_whitespace_only_text_returns_empty_list():
    assert parse_line_list("   \n  \n", 3) == []

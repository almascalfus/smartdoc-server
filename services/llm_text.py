"""Parsing helpers for plain-text (non-JSON) language model output."""


def parse_line_list(text: str, max_items: int) -> list[str]:
    """
    Parse a plain-text response of one item per line into a list.

    Used for "nice to have" LLM calls (follow-up/starter questions) that
    ask the model for one item per line rather than structured JSON, to
    match the rest of this codebase's plain-text prompting style. Blank
    lines are dropped, and a defensive strip removes common leading
    bullet/numbering characters in case the model doesn't follow the
    "no numbering" instruction in the prompt exactly.

    Args:
        text: Raw model output, expected to be one item per line.
        max_items: Maximum number of items to return.

    Returns:
        Up to max_items non-empty, cleaned lines, in order.
    """
    items: list[str] = []

    for line in text.splitlines():
        cleaned = line.strip().lstrip("-•*0123456789.").strip()

        if cleaned:
            items.append(cleaned)

    return items[:max_items]

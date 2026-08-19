from functools import lru_cache

from openai import OpenAI, OpenAIError

from backend.core.config import settings
from backend.core.prompts import build_starter_questions_prompt
from backend.services.llm_text import parse_line_list
from backend.utils.logger import logger


class SuggestionService:
    """Generate example starter questions for the empty chat state."""

    def __init__(self) -> None:
        """Initialize the suggestion service."""
        self.client = OpenAI(
            api_key=settings.openai_api_key,
        )
        self.model = settings.llm_model

    def starter_questions(self, document_filenames: list[str]) -> list[str]:
        """
        Suggest example questions a new user could ask, based on the
        titles of currently indexed documents.

        Results are cached per distinct set of filenames, so re-fetching
        the same empty chat state (e.g. reloading the page) doesn't repeat
        the LLM call - the cache naturally invalidates itself whenever a
        document is uploaded or deleted, since that changes the set.

        Best-effort: returns an empty list (rather than raising) if there
        are no documents yet or the LLM call fails, so a hiccup here never
        breaks the chat UI - it just means no suggestions are shown.

        Args:
            document_filenames: Filenames of currently indexed documents.

        Returns:
            Up to settings.max_starter_questions example questions.
        """
        if not document_filenames:
            return []

        return self._starter_questions_cached(tuple(sorted(document_filenames)))

    @lru_cache(maxsize=32)
    def _starter_questions_cached(self, filenames: tuple[str, ...]) -> list[str]:
        prompt = build_starter_questions_prompt(
            document_filenames=list(filenames),
            max_questions=settings.max_starter_questions,
        )

        try:
            response = self.client.responses.create(
                model=self.model,
                input=prompt,
            )
        except OpenAIError:
            logger.exception(
                "Failed to generate starter questions (model=%s).",
                self.model,
            )
            return []

        return parse_line_list(
            response.output_text.strip(),
            settings.max_starter_questions,
        )


suggestion_service = SuggestionService()

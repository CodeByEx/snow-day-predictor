"""Plain-language weather summaries generated with Google Gemini."""

from __future__ import annotations

import logging

from google import genai
from google.genai import types

logger = logging.getLogger(__name__)

FALLBACK_SUMMARY = "Summary currently unavailable."
REQUEST_TIMEOUT_MS = 20_000

PROMPT_TEMPLATE = (
    "Write a 2-5 sentence weather summary for a student's morning commute. "
    "Mention the temperature, wind, precipitation, visibility, any travel concerns, "
    "and what to wear. Use plain text with no formatting.\n\n"
    "Date: {day}\n"
    "Morning low (6-8:30 AM): {low_temp}\n"
    "Max wind during commute: {wind_speed}\n"
    "Minimum visibility: {visibility}\n"
    "Overnight precipitation (6 PM-8:30 AM): {precipitation}\n"
    "Overnight snowfall: {snow}\n"
    "Freezing rain / ice: {ice}"
)


class SummaryGenerator:
    def __init__(self, api_key: str | None, model: str) -> None:
        self._client = (
            genai.Client(api_key=api_key, http_options=types.HttpOptions(timeout=REQUEST_TIMEOUT_MS))
            if api_key
            else None
        )
        self._model = model

    @property
    def enabled(self) -> bool:
        return self._client is not None

    def generate(self, **weather: str) -> str:
        if self._client is None:
            return FALLBACK_SUMMARY
        try:
            response = self._client.models.generate_content(
                model=self._model,
                contents=PROMPT_TEMPLATE.format(**weather),
            )
            return (response.text or "").strip() or FALLBACK_SUMMARY
        except Exception:  # SDK and network errors should never break the page
            logger.exception("Gemini summary generation failed")
            return FALLBACK_SUMMARY

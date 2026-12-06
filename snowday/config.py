"""Application configuration, loaded from environment variables (and a local .env file)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()


@dataclass(frozen=True)
class Config:
    tomorrow_api_key: str | None
    gemini_api_key: str | None
    gemini_model: str
    latitude: float
    longitude: float
    timezone: str
    model_path: Path

    @classmethod
    def from_env(cls) -> Config:
        return cls(
            tomorrow_api_key=os.getenv("TOMORROW_API_KEY") or None,
            gemini_api_key=os.getenv("GEMINI_API_KEY") or None,
            gemini_model=os.getenv("GEMINI_MODEL", "gemini-flash-lite-latest"),
            latitude=float(os.getenv("LATITUDE", "42.0987")),
            longitude=float(os.getenv("LONGITUDE", "-75.9180")),
            timezone=os.getenv("TIMEZONE", "America/New_York"),
            model_path=Path(os.getenv("MODEL_PATH", "models/snow_day_model.joblib")),
        )

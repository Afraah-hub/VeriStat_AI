"""Application configuration and multi-provider AI client management.

Supports:
- OpenAI GPT API (OPENAI_API_KEY)
- Google Gemini API (GEMINI_API_KEY) — via Gemini's OpenAI-compatible endpoint or REST
- Any OpenAI-compatible endpoint (Groq, OpenRouter, Ollama, Together, etc. via AI_BASE_URL)
"""

from __future__ import annotations

import os
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
FRONTEND_DIR = BASE_DIR / "frontend"
SAMPLE_DATA_PATH = DATA_DIR / "sample_retail_data.csv"

DATA_DIR.mkdir(parents=True, exist_ok=True)
load_dotenv(BASE_DIR / ".env")

PROVIDER_DEFAULTS = {
    "openai": {
        "model": "gpt-4o-mini",
        "base_url": None,
    },
    "gemini": {
        "model": "gemini-2.0-flash",
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai/",
    },
    "custom": {
        "model": "llama-3.3-70b-versatile",
        "base_url": "https://api.groq.com/openai/v1",
    },
}


class AppConfig:
    """Runtime settings for the statistical analyst server."""

    def __init__(self) -> None:
        self.openai_api_key: str = os.getenv("OPENAI_API_KEY", "").strip()
        self.gemini_api_key: str = os.getenv("GEMINI_API_KEY", "").strip()
        self.custom_api_key: str = os.getenv("AI_API_KEY", "").strip()
        self.custom_base_url: str = os.getenv("AI_BASE_URL", "").strip()

        env_provider = os.getenv("AI_PROVIDER", "").strip().lower()
        if env_provider in ("openai", "gemini", "custom"):
            self.ai_provider = env_provider
        elif self.gemini_api_key and not self.openai_api_key:
            self.ai_provider = "gemini"
        elif self.custom_api_key and self.custom_base_url and not self.openai_api_key:
            self.ai_provider = "custom"
        else:
            self.ai_provider = "openai"

        self.openai_model: str = os.getenv("OPENAI_MODEL", "gpt-4o-mini").strip()
        self.gemini_model: str = os.getenv("GEMINI_MODEL", "gemini-2.0-flash").strip()
        self.custom_model: str = os.getenv("AI_MODEL", "llama-3.3-70b-versatile").strip()

        self.default_alpha: float = float(os.getenv("DEFAULT_ALPHA", "0.05"))
        self.max_upload_mb: int = int(os.getenv("MAX_UPLOAD_MB", "50"))

    def active_provider_info(self) -> tuple[str, str, str, str | None]:
        """Return (provider_name, api_key, model, base_url) for the currently active AI provider."""
        if self.ai_provider == "gemini" and self.gemini_api_key:
            return ("gemini", self.gemini_api_key, self.gemini_model, PROVIDER_DEFAULTS["gemini"]["base_url"])
        if self.ai_provider == "custom" and self.custom_api_key and self.custom_base_url:
            return ("custom", self.custom_api_key, self.custom_model, self.custom_base_url)
        if self.openai_api_key:
            return ("openai", self.openai_api_key, self.openai_model, None)
        # Fallback to any key that is present
        if self.gemini_api_key:
            return ("gemini", self.gemini_api_key, self.gemini_model, PROVIDER_DEFAULTS["gemini"]["base_url"])
        if self.custom_api_key and self.custom_base_url:
            return ("custom", self.custom_api_key, self.custom_model, self.custom_base_url)
        return ("none", "", self.openai_model, None)

    def has_ai(self) -> bool:
        provider, key, _, _ = self.active_provider_info()
        return provider != "none" and bool(key)

    # Backwards-compatible alias
    def has_openai(self) -> bool:
        return self.has_ai()

    @property
    def active_model(self) -> str:
        _, _, model, _ = self.active_provider_info()
        return model

    @property
    def active_provider(self) -> str:
        provider, _, _, _ = self.active_provider_info()
        return provider

    def update_ai(
        self,
        provider: str | None = None,
        api_key: str | None = None,
        model: str | None = None,
        base_url: str | None = None,
    ) -> None:
        prov = (provider or self.ai_provider or "openai").strip().lower()
        if prov not in ("openai", "gemini", "custom"):
            prov = "openai"
        self.ai_provider = prov

        if prov == "gemini":
            if api_key is not None and api_key.strip():
                self.gemini_api_key = api_key.strip()
            if model is not None and model.strip():
                self.gemini_model = model.strip()
        elif prov == "custom":
            if api_key is not None and api_key.strip():
                self.custom_api_key = api_key.strip()
            if model is not None and model.strip():
                self.custom_model = model.strip()
            if base_url is not None and base_url.strip():
                self.custom_base_url = base_url.strip()
        else:
            if api_key is not None and api_key.strip():
                self.openai_api_key = api_key.strip()
            if model is not None and model.strip():
                self.openai_model = model.strip()

    # Backwards-compatible alias
    def update_openai(self, api_key: str | None = None, model: str | None = None) -> None:
        self.update_ai(provider="openai", api_key=api_key, model=model)

    def get_openai_client(self):
        """Return an OpenAI SDK client pointing at the active provider (OpenAI, Gemini, or custom)."""
        provider, api_key, _, base_url = self.active_provider_info()
        if provider == "none" or not api_key:
            return None
        try:
            from openai import OpenAI

            if base_url:
                return OpenAI(api_key=api_key, base_url=base_url)
            return OpenAI(api_key=api_key)
        except Exception:
            return None


config = AppConfig()

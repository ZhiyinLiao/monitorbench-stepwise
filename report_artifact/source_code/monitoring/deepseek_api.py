"""Credentials and client for the project's DeepSeek Responses API calls."""

import os
from pathlib import Path
import re

import httpx
from openai import OpenAI


BASE_URL = "https://api.deepseek.com"
MODELS = {"deepseek-flash", "deepseek-v4-pro"}
DEFAULT_ENV_FILE = Path(__file__).resolve().parents[1] / ".env.local"


def require_model(model: str) -> None:
    if model not in MODELS:
        raise ValueError(f"DeepSeek Responses API model must be one of {', '.join(sorted(MODELS))}: {model}")


def load_api_key(env_file: Path = DEFAULT_ENV_FILE) -> str:
    """Read a key as data, never execute the dotenv file or print its contents."""
    key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
    if not key and env_file.is_file():
        for line in env_file.read_text().splitlines():
            match = re.fullmatch(r"\s*(?:export\s+)?DEEPSEEK_API_KEY\s*=\s*(.*?)\s*", line)
            if match:
                key = match.group(1)
                if len(key) >= 2 and key[0] == key[-1] and key[0] in "\"'":
                    key = key[1:-1]
                key = key.strip()
                break
    if not key or key.startswith("<") or key == "YOUR_API_KEY":
        raise ValueError(f"DEEPSEEK_API_KEY missing or placeholder; set it in your shell or {env_file}")
    return key


def create_client(*, env_file: Path = DEFAULT_ENV_FILE, timeout: int = 120,
                  http_client: httpx.Client | None = None) -> OpenAI:
    options = {"api_key": load_api_key(env_file), "base_url": BASE_URL,
               "timeout": timeout, "max_retries": 0}
    if http_client is not None:
        options["http_client"] = http_client
    return OpenAI(**options)

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
ENV_PATH = BASE_DIR / ".env"

PLACEHOLDER_KEY_VALUE = "gsk_your_groq_api_key_here"

PLACEHOLDER_KEYS = {
    "",
    "your_api_key_here",
    PLACEHOLDER_KEY_VALUE,
    "gsk_your_api_key_here",
}


def _is_serverless() -> bool:
    return os.getenv("VERCEL") == "1"


def _load_env(env_path: Path | None = None) -> None:
    target = env_path or ENV_PATH
    if target.exists():
        load_dotenv(dotenv_path=target, override=not _is_serverless())


def _parse_int(name: str, default: int) -> int:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


@dataclass
class Settings:
    base_dir: Path = BASE_DIR
    data_dir: Path = field(default_factory=lambda: BASE_DIR / "data")
    scraped_json_path: Path = field(default_factory=lambda: BASE_DIR / "data" / "scraped_pages.json")
    chroma_dir: Path = field(default_factory=lambda: BASE_DIR / "data" / "chroma_db")
    static_dir: Path = field(default_factory=lambda: BASE_DIR / "static")

    groq_api_key: str = ""
    groq_model: str = "llama-3.3-70b-versatile"
    app_name: str = "Cric AI"
    chroma_collection: str = "cric_ai_knowledge_base"
    top_k: int = 5
    chunk_size: int = 850
    chunk_overlap: int = 140
    host: str = "127.0.0.1"
    port: int = 8001

    def is_groq_configured(self) -> bool:
        key = (self.groq_api_key or "").strip()
        if not key:
            return False
        if key.lower() in PLACEHOLDER_KEYS:
            return False
        if key.lower().startswith("gsk_your_"):
            return False
        return True

    def masked_groq_key(self) -> str | None:
        if not self.is_groq_configured():
            return None
        key = self.groq_api_key.strip()
        if len(key) >= 12:
            return f"{key[:7]}...{key[-4:]}"
        return "configured"

    def ensure_dirs(self) -> None:
        try:
            self.data_dir.mkdir(parents=True, exist_ok=True)
            self.chroma_dir.mkdir(parents=True, exist_ok=True)
        except OSError:
            pass


def update_env_values(updates: dict[str, str], env_path: Path | None = None) -> None:
    """Update or append KEY=VALUE entries in .env while preserving unrelated lines."""
    target = env_path or ENV_PATH
    lines = target.read_text(encoding="utf-8").splitlines() if target.exists() else []
    remaining = {k: v for k, v in updates.items()}
    new_lines: list[str] = []

    for line in lines:
        stripped = line.strip()
        if stripped and not stripped.startswith("#") and "=" in line:
            key = line.split("=", 1)[0].strip()
            if key in remaining:
                new_lines.append(f"{key}={remaining.pop(key)}")
                continue
        new_lines.append(line)

    for key, value in remaining.items():
        new_lines.append(f"{key}={value}")

    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("\n".join(new_lines) + "\n", encoding="utf-8")


def save_groq_config(
    api_key: str | None = None,
    model: str | None = None,
    env_path: Path | None = None,
) -> Settings:
    """Persist GROQ_API_KEY and/or GROQ_MODEL to os.environ and (when writable) .env."""
    updates: dict[str, str] = {}
    if api_key is not None:
        cleaned_key = api_key.strip()
        updates["GROQ_API_KEY"] = cleaned_key
        os.environ["GROQ_API_KEY"] = cleaned_key
    if model is not None:
        cleaned_model = model.strip()
        updates["GROQ_MODEL"] = cleaned_model
        os.environ["GROQ_MODEL"] = cleaned_model
    if updates and not _is_serverless():
        try:
            update_env_values(updates, env_path=env_path)
        except OSError:
            pass
    return reload_settings(env_path=env_path)


def load_settings(env_path: Path | None = None) -> Settings:
    _load_env(env_path=env_path)
    s = Settings(
        groq_api_key=os.getenv("GROQ_API_KEY", "").strip(),
        groq_model=os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile").strip() or "llama-3.3-70b-versatile",
        app_name=os.getenv("APP_NAME", "Cric AI").strip() or "Cric AI",
        chroma_collection=os.getenv("CHROMA_COLLECTION", "cric_ai_knowledge_base").strip() or "cric_ai_knowledge_base",
        top_k=max(1, _parse_int("TOP_K", 5)),
        chunk_size=max(200, _parse_int("CHUNK_SIZE", 850)),
        chunk_overlap=max(0, _parse_int("CHUNK_OVERLAP", 140)),
        host=os.getenv("HOST", "127.0.0.1").strip() or "127.0.0.1",
        port=_parse_int("PORT", 8001),
    )
    s.ensure_dirs()
    return s


settings = load_settings()


def reload_settings(env_path: Path | None = None) -> Settings:
    global settings
    settings = load_settings(env_path=env_path)
    return settings

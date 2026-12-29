"""Единая настройка LLM для агентов (один провайдер и модель для честного сравнения).

Порядок поиска настроек:
1. ``API.json`` в корне проекта (файл в .gitignore, образец — ``API.example.json``);
2. переменные окружения ``LLM_API_KEY`` / ``LLM_BASE_URL`` / ``LLM_MODEL`` (``.env``);
3. если ничего нет — ``None``: агенты работают в режиме без LLM.

Сам ключ нигде не печатается и не попадает в ``repr``.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Protocol

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_API_FILE = PROJECT_ROOT / "API.json"


class LLMError(RuntimeError):
    """Ошибка вызова LLM или разбора её ответа."""


class LLMClient(Protocol):
    """Минимальный интерфейс, который нужен агентам (легко подменяется моком в тестах)."""

    def complete_json(self, system: str, user: str) -> Any:
        """Вернуть разобранный JSON-ответ модели."""


@dataclass(frozen=True)
class LLMConfig:
    provider: str  # "gigachat" | "openai"
    credentials: str = field(repr=False)
    model: str | None = None
    scope: str | None = None
    base_url: str | None = None
    verify_ssl_certs: bool = False


def load_llm_config(
    api_file: Path | str | None = None,
    env: Mapping[str, str] | None = None,
) -> LLMConfig | None:
    """Прочитать настройки LLM. Возвращает ``None``, если ключ не задан."""
    path = Path(api_file) if api_file is not None else DEFAULT_API_FILE
    if path.is_file():
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise LLMError(f"Не удалось прочитать {path.name}: {exc}") from exc
        credentials = str(raw.get("credentials") or raw.get("api_key") or "").strip()
        if credentials:
            return LLMConfig(
                provider=str(raw.get("provider") or "gigachat").lower(),
                credentials=credentials,
                model=raw.get("model") or None,
                scope=raw.get("scope") or "GIGACHAT_API_PERS",
                base_url=raw.get("base_url") or None,
                verify_ssl_certs=bool(raw.get("verify_ssl_certs", False)),
            )

    if env is None:
        _load_dotenv()
    environ = os.environ if env is None else env
    key = (environ.get("LLM_API_KEY") or "").strip()
    if key:
        return LLMConfig(
            provider="openai",
            credentials=key,
            model=(environ.get("LLM_MODEL") or None),
            base_url=(environ.get("LLM_BASE_URL") or None),
        )
    return None


def _load_dotenv() -> None:
    try:
        from dotenv import load_dotenv
    except ImportError:  # python-dotenv необязателен для работы
        return
    load_dotenv(PROJECT_ROOT / ".env", override=False)


_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)


def parse_json_response(text: str) -> Any:
    """Достать JSON из ответа модели (с ограждением ```json``` или с обрамляющим текстом)."""
    if not isinstance(text, str) or not text.strip():
        raise LLMError("Пустой ответ модели")
    candidates = [text.strip()]
    fence = _FENCE_RE.search(text)
    if fence:
        candidates.insert(0, fence.group(1).strip())
    for opener, closer in (("[", "]"), ("{", "}")):
        start, end = text.find(opener), text.rfind(closer)
        if start != -1 and end > start:
            candidates.append(text[start : end + 1])
    for candidate in candidates:
        try:
            return json.loads(candidate)
        except json.JSONDecodeError:
            continue
    raise LLMError("Ответ модели не является корректным JSON")


class ChatLLM:
    """Обёртка над chat-моделью LangChain, возвращающая разобранный JSON."""

    def __init__(self, model: Any, name: str = "llm") -> None:
        self._model = model
        self.name = name

    def complete_json(self, system: str, user: str) -> Any:
        try:
            response = self._model.invoke([("system", system), ("human", user)])
        except Exception as exc:  # сеть, авторизация, лимиты провайдера
            raise LLMError(f"Ошибка вызова LLM: {type(exc).__name__}") from exc
        content = getattr(response, "content", response)
        if isinstance(content, list):
            content = "".join(part if isinstance(part, str) else str(part.get("text", "")) for part in content)
        return parse_json_response(str(content))


class SharedModelAdapter:
    """Expose the common Groq/Ollama transport through ComplianceAgent's protocol."""

    def __init__(self, model: Any) -> None:
        self._model = model
        self.provider = getattr(model, "provider", "shared")
        self.model = getattr(model, "model", "test")
        self.name = f"{self.provider}:{self.model}"

    def complete_json(self, system: str, user: str) -> Any:
        try:
            return self._model.complete_json(system, user)
        except Exception as exc:
            # Do not expose credentials or raw provider responses in compliance traces.
            raise LLMError(f"Ошибка вызова общей LLM: {type(exc).__name__}") from exc


def build_llm(config: LLMConfig | None = None) -> LLMClient | None:
    """Создать клиент по конфигурации; ``None`` — режим без LLM."""
    if config is None:
        _load_dotenv()
        if (os.getenv("LLM_PROVIDER") or "").strip().lower() in {"groq", "ollama"}:
            from agents.content_agent.llm import get_model
            try:
                return SharedModelAdapter(get_model())
            except Exception as exc:
                raise LLMError(f"Не удалось настроить общую LLM: {type(exc).__name__}") from exc
    config = config if config is not None else load_llm_config()
    if config is None:
        return None
    if config.provider == "gigachat":
        try:
            from langchain_gigachat import GigaChat
        except ImportError as exc:
            raise LLMError("Не установлен пакет langchain-gigachat") from exc
        kwargs: dict[str, Any] = {
            "credentials": config.credentials,
            "scope": config.scope or "GIGACHAT_API_PERS",
            "verify_ssl_certs": config.verify_ssl_certs,
            "temperature": 0.0,
        }
        if config.model:
            kwargs["model"] = config.model
        return ChatLLM(GigaChat(**kwargs), name=f"gigachat:{config.model or 'default'}")
    if config.provider == "openai":
        try:
            from langchain_openai import ChatOpenAI
        except ImportError as exc:
            raise LLMError("Не установлен пакет langchain-openai") from exc
        kwargs = {"api_key": config.credentials, "temperature": 0.0}
        if config.model:
            kwargs["model"] = config.model
        if config.base_url:
            kwargs["base_url"] = config.base_url
        return ChatLLM(ChatOpenAI(**kwargs), name=f"openai:{config.model or 'default'}")
    raise LLMError(f"Неизвестный провайдер LLM: {config.provider}")

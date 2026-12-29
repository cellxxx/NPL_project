"""Structured LLM clients for Groq and local Ollama."""
import json
import os
from time import perf_counter, sleep
from typing import Protocol, TypeVar
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from dotenv import load_dotenv
from groq import APIConnectionError, APIStatusError, Groq
from pydantic import BaseModel

T = TypeVar("T", bound=BaseModel)


class JsonModel(Protocol):
    def generate(self, system: str, user: str, schema: type[T],
                 max_tokens: int = 768) -> T: ...


class OllamaModel:
    provider = "ollama"

    def __init__(self) -> None:
        load_dotenv()
        self.model = os.getenv("LLM_MODEL") or "qwen2.5:3b"
        self.url = (os.getenv("OLLAMA_URL") or "http://127.0.0.1:11434").rstrip("/")
        self.num_ctx = int(os.getenv("OLLAMA_NUM_CTX", "8192"))
        self.timeout = float(os.getenv("OLLAMA_TIMEOUT", "300"))

    def generate(self, system: str, user: str, schema: type[T],
                 max_tokens: int = 768) -> T:
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "stream": False,
            "format": schema.model_json_schema(),
            "options": {
                "temperature": 0, "seed": 42,
                "num_ctx": self.num_ctx, "num_predict": max_tokens,
            },
            "keep_alive": "10m",
        }
        return schema.model_validate_json(self._complete(payload))

    def complete_json(self, system: str, user: str) -> object:
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": wrapped_json_instruction(system)},
                {"role": "user", "content": user},
            ],
            "stream": False,
            "format": "json",
            "options": {"temperature": 0, "num_ctx": self.num_ctx, "num_predict": 4096},
            "keep_alive": "10m",
        }
        return unwrap_json(self._complete(payload))

    def _complete(self, payload: dict) -> str:
        request = Request(self.url + "/api/chat",
                          data=json.dumps(payload).encode(),
                          headers={"Content-Type": "application/json"})
        try:
            with urlopen(request, timeout=self.timeout) as response:
                result = json.load(response)
        except HTTPError as exc:
            detail = exc.read().decode(errors="replace")[:500]
            raise RuntimeError(f"Ollama HTTP {exc.code}: {detail}") from exc
        except (URLError, TimeoutError) as exc:
            raise RuntimeError(
                "Ollama недоступна: запусти Ollama и выполни ollama pull "
                + self.model
            ) from exc
        if result.get("done_reason") == "length":
            raise ValueError("LLM output reached token limit; increase max_tokens")
        return result["message"]["content"]


def strict_schema(schema: type[BaseModel]) -> dict:
    """Convert the project's non-recursive Pydantic schemas to strict JSON Schema."""
    root = schema.model_json_schema()
    definitions = root.get("$defs", {})

    def convert(node):
        if isinstance(node, list):
            return [convert(item) for item in node]
        if not isinstance(node, dict):
            return node
        if "$ref" in node:
            key = node["$ref"].removeprefix("#/$defs/")
            return convert(definitions[key])
        result = {key: convert(value) for key, value in node.items()
                  if key not in ("$defs", "default", "title")}
        if result.get("type") == "object":
            result["additionalProperties"] = False
            result["required"] = list(result.get("properties", {}))
        return result

    return convert(root)


class GroqModel:
    provider = "groq"

    def __init__(self) -> None:
        load_dotenv()
        self.api_key = os.getenv("LLM_API_KEY") or os.getenv("GROQ_API_KEY")
        if not self.api_key:
            raise ValueError("Укажи LLM_API_KEY в локальном .env (ключ Groq).")
        self.model = os.getenv("LLM_MODEL") or "openai/gpt-oss-120b"
        # SDK 1.x appends /openai/v1 itself. Accept the earlier .env value too.
        self.url = (os.getenv("LLM_BASE_URL") or "https://api.groq.com").rstrip("/").removesuffix("/openai/v1")
        self.timeout = float(os.getenv("LLM_TIMEOUT", "90"))
        self.max_retries = int(os.getenv("LLM_MAX_RETRIES", "2"))
        self.max_retry_wait = float(os.getenv("LLM_MAX_RETRY_WAIT", "65"))
        self.reasoning_effort = os.getenv("GROQ_REASONING_EFFORT", "low")
        self.request_count = 0
        self.retry_wait_seconds = 0.0
        self.rate_limit_hits = 0
        # The official SDK supplies the supported HTTP transport and client headers.
        # Disable its built-in retries so our bounded retries and counters remain accurate.
        self.client = Groq(api_key=self.api_key, base_url=self.url,
                           timeout=self.timeout, max_retries=0)

    def generate(self, system: str, user: str, schema: type[T],
                 max_tokens: int = 768) -> T:
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system +
                 "\nЗаполняй все поля JSON-схемы. Неиспользуемые строки оставляй пустыми, "
                 "списки — пустыми; для search/read_section ставь status=unknown."},
                {"role": "user", "content": user},
            ],
            "stream": False,
            "temperature": 0,
            "max_completion_tokens": max_tokens + 1024,
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": schema.__name__, "strict": True,
                    "schema": strict_schema(schema),
                },
            },
        }
        return schema.model_validate_json(self._complete(payload))

    def complete_json(self, system: str, user: str) -> object:
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": wrapped_json_instruction(system)},
                {"role": "user", "content": user},
            ],
            "stream": False,
            "temperature": 0,
            "max_completion_tokens": 4096,
            "response_format": {"type": "json_object"},
        }
        return unwrap_json(self._complete(payload))

    def _complete(self, payload: dict) -> str:
        if self.model.startswith("openai/gpt-oss-"):
            payload["reasoning_effort"] = self.reasoning_effort
            payload["include_reasoning"] = False
        for attempt in range(self.max_retries + 1):
            self.request_count += 1
            try:
                output = self.client.chat.completions.create(**payload)
                break
            except APIStatusError as exc:
                code = exc.status_code
                if code == 429:
                    self.rate_limit_hits += 1
                if code == 400:
                    try:
                        error = exc.response.json().get("error", {})
                    except (ValueError, AttributeError):
                        error = {}
                    if isinstance(error, dict) and error.get("code") == "output_parse_failed":
                        if attempt < self.max_retries:
                            instruction = ("\nВерни только валидный JSON, соответствующий запрошенной "
                                           "схеме. Не добавляй рассуждения, Markdown или текст вне JSON.")
                            system_message = payload["messages"][0]
                            if not system_message["content"].endswith(instruction):
                                system_message["content"] += instruction
                            continue
                        # Failed generations can contain excerpts of the student's document.
                        raise RuntimeError("Groq HTTP 400: output_parse_failed — "
                                           "не удалось получить валидный JSON после повторных запросов.") from None
                detail = exc.response.text.replace(self.api_key, "[REDACTED]")[:500]
                if code in (429, 500, 502, 503, 504) and attempt < self.max_retries:
                    try:
                        delay = max(1.0, float(exc.response.headers.get("Retry-After")
                                               or 2 ** (attempt + 1)))
                    except (ValueError, TypeError):
                        delay = float(2 ** (attempt + 1))
                    if delay <= self.max_retry_wait:
                        wait_start = perf_counter()
                        sleep(delay)
                        self.retry_wait_seconds += perf_counter() - wait_start
                        continue
                hint = (" Проверь ключ." if code == 401 else
                        " Проверь лимиты, доступность модели и тариф в Groq Console."
                        if code in (403, 404, 429) else "")
                raise RuntimeError(f"Groq HTTP {code}: {detail}{hint}") from None
            except APIConnectionError:
                raise RuntimeError("Не удалось подключиться к Groq API. Проверь интернет.") from None
        if not output.choices:
            raise ValueError("Groq не вернул ни одного варианта ответа.")
        choice = output.choices[0]
        if choice.finish_reason != "stop":
            raise ValueError(f"Groq не завершил генерацию: {choice.finish_reason}")
        content = choice.message.content
        if not content:
            raise ValueError("Groq вернул пустой ответ.")
        return content


def wrapped_json_instruction(system: str) -> str:
    return system + ('\nТехнический формат ответа: оберни запрошенный JSON (массив или объект) '
                     'в JSON-объект с единственным ключом "result". '
                     'Не добавляй других ключей во внешний объект.')


def unwrap_json(content: str) -> object:
    parsed = json.loads(content)
    if not isinstance(parsed, dict) or set(parsed) != {"result"}:
        raise ValueError("Ожидался JSON-объект с ключом result.")
    result = parsed["result"]
    if not isinstance(result, (dict, list)):
        raise ValueError("Ожидался JSON-массив или JSON-объект внутри result.")
    return result


def get_model() -> JsonModel:
    load_dotenv()
    provider = (os.getenv("LLM_PROVIDER") or
                ("groq" if os.getenv("LLM_API_KEY") or os.getenv("GROQ_API_KEY")
                 else "ollama")).lower().strip()
    if provider == "groq":
        return GroqModel()
    if provider == "ollama":
        return OllamaModel()
    raise ValueError("LLM_PROVIDER должен быть groq или ollama.")

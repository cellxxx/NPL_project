"""Тесты загрузки настроек LLM (``API.json`` → ``.env`` → без LLM) и разбора JSON-ответа модели.

Проверяют, что ключ не попадает в ``repr`` и что без настроек агент работает без LLM.
"""

import json

import pytest

from agents.llm import LLMError, load_llm_config, parse_json_response


def test_loads_gigachat_config_from_api_json(tmp_path):
    api = tmp_path / "API.json"
    api.write_text(json.dumps({"credentials": "secret-key", "scope": "GIGACHAT_API_PERS", "model": "GigaChat"}), encoding="utf-8")
    config = load_llm_config(api_file=api, env={})
    assert config is not None
    assert config.provider == "gigachat"
    assert config.credentials == "secret-key"
    assert config.scope == "GIGACHAT_API_PERS"


def test_secret_is_not_in_repr(tmp_path):
    api = tmp_path / "API.json"
    api.write_text(json.dumps({"credentials": "secret-key"}), encoding="utf-8")
    config = load_llm_config(api_file=api, env={})
    assert "secret-key" not in repr(config)


def test_empty_api_json_falls_back_to_env(tmp_path):
    api = tmp_path / "API.json"
    api.write_text(json.dumps({"credentials": ""}), encoding="utf-8")
    config = load_llm_config(api_file=api, env={"LLM_API_KEY": "k", "LLM_MODEL": "m", "LLM_BASE_URL": "http://x"})
    assert config is not None and config.provider == "openai"
    assert config.model == "m" and config.base_url == "http://x"


def test_no_config_means_no_llm(tmp_path):
    assert load_llm_config(api_file=tmp_path / "missing.json", env={}) is None


def test_broken_api_json_raises(tmp_path):
    api = tmp_path / "API.json"
    api.write_text("{not json", encoding="utf-8")
    with pytest.raises(LLMError):
        load_llm_config(api_file=api, env={})


@pytest.mark.parametrize(
    "text",
    ['[{"a": 1}]', '```json\n[{"a": 1}]\n```', 'Вот ответ: [{"a": 1}] — готово'],
)
def test_parse_json_response_variants(text):
    assert parse_json_response(text) == [{"a": 1}]


def test_parse_json_response_rejects_garbage():
    with pytest.raises(LLMError):
        parse_json_response("это не json")
    with pytest.raises(LLMError):
        parse_json_response("")

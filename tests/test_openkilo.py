"""Regression tests for the OpenKilo default provider."""

from __future__ import annotations

import io
import json
from pathlib import Path
from unittest import mock

from zimzilla import openai_compat, openkilo, sources
from zimzilla.config import Config, DEFAULT_BASE_URL, DEFAULT_MODEL


def test_openkilo_is_the_default() -> None:
    assert DEFAULT_BASE_URL == openkilo.DEFAULT_BASE_URL
    assert DEFAULT_MODEL == openkilo.DEFAULT_MODEL
    assert DEFAULT_MODEL == "nvidia/nemotron-3.5-super-vl:free"
    assert openkilo.FALLBACK_MODELS[0] == DEFAULT_MODEL
    assert sources.active_key(DEFAULT_BASE_URL) == "openkilo"
    assert "openkilo" in sources.BUILTIN_KEYS


def test_kilo_uses_openrouter_compatible_paths_without_v1() -> None:
    base = "https://api.kilo.ai/api/openrouter/"
    assert openai_compat.resolve_protocol(base) == "openai"
    assert openai_compat.chat_completions_url(base) == (
        "https://api.kilo.ai/api/openrouter/chat/completions"
    )
    assert openai_compat.models_url(base) == (
        "https://api.kilo.ai/api/openrouter/models"
    )


def test_anonymous_provider_application_preserves_explicit_protocol(tmp_path: Path) -> None:
    cfg = Config(base_url=openkilo.DEFAULT_BASE_URL, protocol="anthropic")
    with mock.patch.object(openkilo, "PROFILE", tmp_path / "missing"), \
         mock.patch.dict("os.environ", {}, clear=True):
        origin, model = openkilo.apply_to(cfg)

    assert origin == "OpenKilo anonymous access"
    assert model == openkilo.DEFAULT_MODEL
    assert cfg.auth_token == "anonymous"
    assert cfg.api_key == ""
    assert cfg.protocol == "anthropic"


def test_catalog_parsing_and_cache_feed_sources() -> None:
    payload = {
        "data": [
            {
                "id": "vendor/coder:free",
                "name": "Coder",
                "context_length": 262144,
                "pricing": {"prompt": "0", "completion": "0"},
                "supported_parameters": ["tools", "tool_choice"],
                "top_provider": {"max_completion_tokens": 32768},
            },
            {
                "id": "vendor/paid",
                "name": "Paid",
                "pricing": {"prompt": "0.000001", "completion": "0.000002"},
            },
        ]
    }

    class Response(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *args):
            self.close()

    openkilo.clear_cache()
    with mock.patch.object(
        openkilo.urllib.request,
        "urlopen",
        return_value=Response(json.dumps(payload).encode()),
    ) as urlopen:
        models, err = openkilo.fetch_models(use_cache=False)

    assert err == ""
    assert models is not None
    assert models[0].free and models[0].tools
    assert models[0].context_length == 262144
    assert models[0].max_output == 32768
    assert openkilo.price_for(models[0].id, models) == (0.0, 0.0)
    assert openkilo.price_for(models[1].id, models) == (1.0, 2.0)
    assert sources.models_for(openkilo.DEFAULT_BASE_URL) == (
        "vendor/coder:free", "vendor/paid"
    )
    assert sources.context_window_for(
        openkilo.DEFAULT_BASE_URL, "vendor/coder:free"
    ) == 262144
    assert sources.max_output_for(
        openkilo.DEFAULT_BASE_URL, "vendor/coder:free"
    ) == 32768
    assert urlopen.call_args.args[0].full_url == openkilo.MODELS_URL
    assert "Authorization" not in urlopen.call_args.args[0].headers
    openkilo.clear_cache()


def test_cold_catalog_uses_openkilo_fallback_not_another_provider() -> None:
    openkilo.clear_cache()
    assert sources.models_for(openkilo.DEFAULT_BASE_URL) == openkilo.FALLBACK_MODELS

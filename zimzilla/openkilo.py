"""OpenKilo/Kilo Gateway as Scavenger's zero-configuration default provider.

OpenKilo is an OpenCode plugin that exposes Kilo Gateway's OpenRouter-compatible
API. Scavenger cannot load the TypeScript plugin directly, so this module uses
the same public endpoints and authentication convention as OpenKilo:

* models: ``https://api.kilo.ai/api/openrouter/models``
* chat: ``https://api.kilo.ai/api/openrouter/chat/completions``
* free access token: ``anonymous``

The live catalogue is authoritative.  The small fallback list only keeps a
fresh or offline launch usable until the catalogue has been fetched.
"""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

HOST = "api.kilo.ai"
DEFAULT_BASE_URL = "https://api.kilo.ai/api/openrouter"
MODELS_URL = f"{DEFAULT_BASE_URL}/models"
ANONYMOUS_TOKEN = "anonymous"
DEFAULT_MODEL = "nvidia/nemotron-3.5-super-vl:free"

# Free models documented by OpenKilo.  Kilo's live catalogue can add or remove
# entries at any time, so callers should prefer fetch_models() when practical.
FALLBACK_MODELS: tuple[str, ...] = (
    DEFAULT_MODEL,
    "z-ai/glm-5:free",
    "deepseek/deepseek-r1-0528:free",
    "meta-llama/llama-3.3-70b-instruct:free",
    "minimax/minimax-m2.5:free",
    "google/gemma-3-27b-it:free",
    "mistralai/mistral-small-3.1-24b-instruct:free",
)
PREFERRED_FREE_MODELS: tuple[str, ...] = FALLBACK_MODELS

ZIMZILLA_HOME = Path(os.environ.get("ZIMZILLA_HOME") or (Path.home() / ".zimzilla"))
PROFILE = ZIMZILLA_HOME / "openkilo" / "source"
CACHE_TTL = 3600.0


@dataclass(frozen=True)
class Model:
    """One model returned by Kilo Gateway's OpenRouter-compatible catalogue."""

    id: str
    label: str = ""
    description: str = ""
    context_length: int | None = None
    max_output: int | None = None
    price_in: float = 0.0
    price_out: float = 0.0
    supported: tuple[str, ...] = field(default_factory=tuple)
    priced: bool = False

    @property
    def free(self) -> bool:
        return self.id.endswith(":free") or (
            self.priced and self.price_in == 0.0 and self.price_out == 0.0
        )

    @property
    def tools(self) -> bool:
        # Some Kilo entries omit supported_parameters.  An absent list is not
        # evidence that tools are unavailable, so only reject an explicit list
        # that lacks both OpenAI tool-call parameter spellings.
        return not self.supported or bool({"tools", "tool_choice"} & set(self.supported))

    @property
    def blurb(self) -> str:
        bits: list[str] = []
        if self.free:
            bits.append("free")
        elif self.priced:
            bits.append(f"${self.price_in:g}/${self.price_out:g}")
        if self.context_length:
            bits.append(f"{self.context_length // 1000}k ctx")
        if not self.tools:
            bits.append("no tools")
        return " · ".join(bits)


def is_openkilo(base_url: str | None) -> bool:
    """Whether *base_url* points at Kilo Gateway."""
    return HOST in (base_url or "").lower()


active_endpoint = is_openkilo


def current_key() -> str | None:
    from . import sources as sources_mod

    return sources_mod.current_key()


def set_current(key: str) -> None:
    from . import sources as sources_mod

    sources_mod.set_current(key)


def _read_exports(path: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    try:
        text = path.read_text(encoding="utf-8")
    except OSError:
        return out
    for raw in text.splitlines():
        line = raw.strip()
        if not line.startswith("export ") or "=" not in line:
            continue
        name, _, value = line[len("export "):].partition("=")
        name, value = name.strip(), value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        if name:
            out[name] = value
    return out


def load_credentials() -> tuple[str, str, str]:
    """Return ``(token, model, origin)``; anonymous access always exists.

    A paid Kilo/OpenRouter token may be supplied through the environment or the
    optional mode-600 profile.  Without one, OpenKilo's documented
    ``anonymous`` token is used and only zero-priced models are selected.
    """
    if is_openkilo(os.environ.get("OPENAI_BASE_URL")
                   or os.environ.get("ANTHROPIC_BASE_URL")):
        token = (os.environ.get("OPENAI_API_KEY")
                 or os.environ.get("ANTHROPIC_AUTH_TOKEN")
                 or os.environ.get("ANTHROPIC_API_KEY"))
        if token:
            model = (os.environ.get("OPENAI_MODEL")
                     or os.environ.get("ANTHROPIC_MODEL") or "")
            return token, model, "environment"

    exports = _read_exports(PROFILE)
    token = (exports.get("OPENAI_API_KEY")
             or exports.get("ANTHROPIC_AUTH_TOKEN")
             or exports.get("ANTHROPIC_API_KEY"))
    if token:
        model = exports.get("OPENAI_MODEL") or exports.get("ANTHROPIC_MODEL") or ""
        return token, model, str(PROFILE)

    return ANONYMOUS_TOKEN, DEFAULT_MODEL, "OpenKilo anonymous access"


def save_key(token: str, model: str = "") -> Path:
    """Store an optional paid Kilo key in Scavenger's standard profile format."""
    PROFILE.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.chmod(PROFILE.parent, 0o700)
    except OSError:
        pass
    body = (
        f'export OPENAI_BASE_URL="{DEFAULT_BASE_URL}"\n'
        f'export OPENAI_API_KEY="{token.strip()}"\n'
        f'export OPENAI_MODEL="{model.strip()}"\n'
    )
    fd = os.open(PROFILE, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        fh.write(body)
    try:
        os.chmod(PROFILE, 0o600)
    except OSError:
        pass
    return PROFILE


def apply_to(cfg) -> tuple[str, str]:
    """Point *cfg* at OpenKilo, using anonymous access when no key is set."""
    token, model, origin = load_credentials()
    cfg.base_url = DEFAULT_BASE_URL
    cfg.auth_token = token
    cfg.api_key = ""
    cfg.model = model or DEFAULT_MODEL
    if cfg.protocol == "auto":
        cfg.protocol = "openai"
    return origin, cfg.model


def applies_to_default_endpoint(base_url: str | None) -> bool:
    """Whether a remembered OpenKilo selection may replace *base_url*."""
    url = (base_url or "").strip().lower()
    if is_openkilo(url):
        return False
    if not url:
        return True
    return "localhost" in url or "127.0.0.1" in url or "logfare.ai" in url


def looks_like_key(value: str) -> bool:
    value = value.strip()
    return len(value) >= 12 and not any(c.isspace() for c in value)


_CACHE: dict[str, tuple[list[Model], float]] = {}


def _as_int(value) -> int | None:
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return None
    return parsed if parsed > 0 else None


def _parse_models(payload: dict) -> list[Model]:
    out: list[Model] = []
    for entry in payload.get("data") or []:
        if not isinstance(entry, dict):
            continue
        model_id = str(entry.get("id") or "").strip()
        if not model_id:
            continue

        pricing = entry.get("pricing") if isinstance(entry.get("pricing"), dict) else {}
        priced = False
        price_in = price_out = 0.0
        try:
            # OpenRouter-compatible catalogues publish dollars per token;
            # Scavenger displays dollars per million tokens.
            price_in = float(pricing["prompt"]) * 1_000_000
            price_out = float(pricing["completion"]) * 1_000_000
            priced = True
        except (KeyError, TypeError, ValueError):
            pass

        top = entry.get("top_provider") if isinstance(entry.get("top_provider"), dict) else {}
        context = _as_int(entry.get("context_length")) or _as_int(top.get("context_length"))
        max_output = _as_int(top.get("max_completion_tokens"))
        params = entry.get("supported_parameters") or []
        supported = tuple(str(p) for p in params if isinstance(p, str))
        out.append(Model(
            id=model_id,
            label=str(entry.get("name") or ""),
            description=str(entry.get("description") or ""),
            context_length=context,
            max_output=max_output,
            price_in=price_in,
            price_out=price_out,
            supported=supported,
            priced=priced,
        ))
    return out


def fetch_models(token: str = ANONYMOUS_TOKEN, *, timeout: float = 20.0,
                 use_cache: bool = True) -> tuple[list[Model] | None, str]:
    """Fetch Kilo's live model registry without raising into the TUI."""
    token = (token or ANONYMOUS_TOKEN).strip()
    if use_cache:
        hit = _CACHE.get(token)
        if hit and (time.monotonic() - hit[1]) < CACHE_TTL:
            return list(hit[0]), ""

    headers = {
        "accept": "application/json",
        "User-Agent": "Scavenger OpenKilo provider",
    }
    # OpenKilo fetches the public model registry without credentials. A paid
    # token is still sent when supplied so account-specific visibility can be
    # reflected, but the anonymous marker belongs on chat requests only.
    if token != ANONYMOUS_TOKEN:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(MODELS_URL, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as response:
            payload = json.loads(response.read().decode("utf-8", "replace"))
    except urllib.error.HTTPError as exc:
        if exc.code in (401, 403):
            return None, "Kilo credential rejected (401/403) — check token or quota"
        return None, f"HTTP {exc.code} from {HOST}"
    except (urllib.error.URLError, OSError, ValueError) as exc:
        # Handle TLS/SSL EOF and connection errors gracefully
        err_msg = str(exc)
        if "EOF" in err_msg or "closed" in err_msg.lower():
            return None, "Kilo gateway connection closed (EOF) — check network/proxy/Tor routing"
        return None, f"could not reach {HOST}: {err_msg}"

    models = _parse_models(payload if isinstance(payload, dict) else {})
    _CACHE[token] = (models, time.monotonic())
    return list(models), ""


def free_models(token: str = ANONYMOUS_TOKEN, **kwargs) -> tuple[list[Model] | None, str]:
    models, err = fetch_models(token, **kwargs)
    if models is None:
        return None, err
    return [model for model in models if model.free], ""


def usable_free_models(token: str = ANONYMOUS_TOKEN,
                       **kwargs) -> tuple[list[Model] | None, str]:
    models, err = free_models(token, **kwargs)
    if models is None:
        return None, err
    return [model for model in models if model.tools], ""


def default_free_model(token: str = ANONYMOUS_TOKEN, **kwargs) -> str:
    """Choose a coding-capable free model, with a deterministic offline fallback."""
    kwargs.setdefault("timeout", 5.0)
    models, _ = usable_free_models(token, **kwargs)
    if not models:
        return DEFAULT_MODEL
    by_id = {model.id: model for model in models}
    for model_id in PREFERRED_FREE_MODELS:
        if model_id in by_id:
            return model_id
    return sorted(by_id)[0]


def model_ids(token: str = ANONYMOUS_TOKEN, **kwargs) -> tuple[list[str] | None, str]:
    models, err = fetch_models(token, **kwargs)
    if models is None:
        return None, err
    return [model.id for model in models], ""


def cached_models() -> list[Model] | None:
    newest: tuple[list[Model], float] | None = None
    for entry in _CACHE.values():
        if newest is None or entry[1] > newest[1]:
            newest = entry
    if newest is None or (time.monotonic() - newest[1]) >= CACHE_TTL:
        return None
    return list(newest[0])


def cached_ids() -> list[str] | None:
    models = cached_models()
    return [model.id for model in models] if models is not None else None


def catalog_age() -> float | None:
    if not _CACHE:
        return None
    newest = max(entry[1] for entry in _CACHE.values())
    return time.monotonic() - newest


def clear_cache() -> None:
    _CACHE.clear()


def price_for(model: str, models: list[Model] | None) -> tuple[float, float] | None:
    if not models:
        return None
    for entry in models:
        if entry.id == model:
            if entry.free:
                return (0.0, 0.0)
            return (entry.price_in, entry.price_out) if entry.priced else None
    return None

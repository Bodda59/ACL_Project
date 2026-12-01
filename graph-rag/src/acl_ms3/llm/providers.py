"""Chat calls to OpenAI-compatible endpoints. A model id is "<provider>:<model name>"."""
import json
import math
import os
import re
import time
import urllib.error
import urllib.request

from acl_ms3 import config  # noqa: F401  (loads .env)

# provider -> (base URL, environment variable holding the key)
PROVIDERS = {
    "groq": ("https://api.groq.com/openai/v1", "GROQ_API_KEY"),
    "ollama": ("https://ollama.com/v1", "OLLAMA_API_KEY"),
    "mistral": ("https://api.mistral.ai/v1", "MISTRAL_API_KEY"),
    "gemini": ("https://generativelanguage.googleapis.com/v1beta/openai", "GEMINI_API_KEY"),
    "openrouter": ("https://openrouter.ai/api/v1", "OPENROUTER_API_KEY"),
}
TIMEOUT_S = float(os.getenv("LLM_TIMEOUT_S", "60"))
# Per-process state is scoped to the actual secret and model; replacing a key starts fresh.
_CREDENTIAL_COOLDOWNS = {}
_PREFERRED_CREDENTIAL = {}


class ApiError(Exception):
    """Any failure to get an answer. Details are deliberately not carried to the interface."""

    def __init__(self, message, *, retry_after_s=None, finish_reason=None, usage=None):
        super().__init__(message)
        self.retry_after_s = retry_after_s
        self.finish_reason = finish_reason
        self.usage = usage if isinstance(usage, dict) else {}
        self.credential_slot = None
        self.credential_attempts = []
        self.credentials_exhausted = False


def available_models() -> list[str]:
    return [m.strip() for m in os.getenv("LLM_MODELS", "").split(",") if m.strip()]


def credential_slots(provider: str) -> list[str]:
    """Configured key variable names, primary then numbered backups; no secret output."""
    if provider not in PROVIDERS:
        return []
    base = PROVIDERS[provider][1]
    extras = sorted((name for name in os.environ if re.fullmatch(re.escape(base) + r"_(?:[2-9]|[1-9][0-9]+)", name)),
                    key=lambda name: int(name.rsplit('_', 1)[1]))
    result, seen = [], set()
    for name in [base, *extras]:
        key = os.getenv(name, '').strip()
        if key and key not in seen:
            result.append(name)
            seen.add(key)
    return result


def chat(model_id: str, messages: list[dict], *, max_completion_tokens: int | None = None) -> dict:
    """Use authorised team credentials with bounded per-key retries and independent cooldowns."""
    slots = credential_slots(model_id.partition(':')[0])
    if not slots:
        raise ApiError("missing key")
    preferred = _PREFERRED_CREDENTIAL.get(model_id)
    if preferred in slots:
        slots = [preferred, *[slot for slot in slots if slot != preferred]]
    attempts, cooling = [], []
    last_error = None
    for slot in slots:
        secret = os.environ[slot].strip()
        identity = (model_id, secret)
        remaining = _CREDENTIAL_COOLDOWNS.get(identity, 0) - time.monotonic()
        if remaining > 0:
            cooling.append(remaining)
            attempts.append({"credential_slot": slot, "result": "cooldown", "retry_after_s": round(remaining, 3)})
            continue
        for number in range(3):
            try:
                answer = _chat_once(model_id, messages, secret,
                                    max_completion_tokens=max_completion_tokens)
            except ApiError as error:
                attempt = {"credential_slot": slot, "result": str(error)}
                if error.retry_after_s is not None:
                    attempt['retry_after_s'] = error.retry_after_s
                attempts.append(attempt)
                error.credential_slot, error.credential_attempts = slot, list(attempts)
                last_error = error
                if str(error) == "HTTP 401":
                    break  # This credential was rejected; another authorised credential may work.
                if str(error) != "HTTP 429":
                    raise  # Do not treat payment/access/model/content/service errors as bad credentials.
                wait = error.retry_after_s if error.retry_after_s is not None else 20 * (number + 1)
                if not math.isfinite(wait) or wait < 0:
                    wait = 60
                if number < 2 and wait <= 60:
                    time.sleep(max(1, wait))
                    continue
                # Never revisit this key early. A minimum minute avoids flapping between keys.
                cooldown = max(60, wait)
                _CREDENTIAL_COOLDOWNS[identity] = time.monotonic() + cooldown
                cooling.append(cooldown)
                break
            attempts.append({"credential_slot": slot, "result": "OK"})
            _PREFERRED_CREDENTIAL[model_id] = slot
            answer.update(credential_slot=slot, credential_attempts=list(attempts))
            return answer
    if cooling:
        # All available credentials were rejected or are cooling; leave the job pending.
        error = ApiError("HTTP 429", retry_after_s=min(cooling))
        error.credentials_exhausted = True
    else:
        error = last_error or ApiError("missing key")
    error.credential_slot = last_error.credential_slot if last_error else None
    error.credential_attempts = attempts
    raise error


def _chat_once(model_id: str, messages: list[dict], key: str, *,
               max_completion_tokens: int | None = None) -> dict:
    """One request with one credential; normalize transport errors without response bodies."""
    try:
        provider, _, name = model_id.partition(":")
        base, _ = PROVIDERS[provider]
        if not name.strip():
            raise ApiError("missing model name")
        headers = {"Content-Type": "application/json", "User-Agent": "acl-ms3"}
        headers["Authorization"] = f"Bearer {key}"
        payload = {"model": name, "messages": messages, "temperature": 0}
        if max_completion_tokens is not None:
            if not isinstance(max_completion_tokens, int) or max_completion_tokens <= 0:
                raise ApiError("invalid completion limit")
            parameter = "max_completion_tokens" if provider == "groq" else "max_tokens"
            payload[parameter] = max_completion_tokens
        body = json.dumps(payload).encode()
        request = urllib.request.Request(f"{base}/chat/completions", data=body, headers=headers)
        started = time.perf_counter()
        with urllib.request.urlopen(request, timeout=TIMEOUT_S) as response:
            payload = json.load(response)
        latency = time.perf_counter() - started
        choice = payload["choices"][0]
        if choice.get("finish_reason") != "stop":
            raise ApiError("incomplete answer", finish_reason=choice.get("finish_reason"),
                           usage=payload.get("usage"))
        # some reasoning models put their thinking inside the answer; keep only the answer
        text = re.sub(r"<think\b[^>]*>.*?</think\s*>", "", choice["message"]["content"],
                      flags=re.DOTALL | re.IGNORECASE).strip()
        if re.search(r"</?think\b", text, re.IGNORECASE):
            raise ApiError("unfinished answer")
        if not text:
            raise ApiError("empty answer")
        usage = payload.get("usage") or {}
        return {"text": text, "latency_s": round(latency, 3),
                "input_tokens": usage.get("prompt_tokens"),
                "output_tokens": usage.get("completion_tokens")}
    except ApiError:
        raise
    except urllib.error.HTTPError as error:   # the status code helps check_models.py
        try:
            retry = max(0.0, float((error.headers or {}).get("retry-after", "")))
        except (TypeError, ValueError):
            retry = None
        raise ApiError(f"HTTP {error.code}", retry_after_s=retry) from None
    except Exception as error:  # network, HTTP status, bad JSON, unknown provider
        raise ApiError(type(error).__name__) from None

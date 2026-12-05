"""Unified LLM client with SHA-256 disk cache, JSONL ledger, and hard USD spend cap.

Supports:
  - OpenRouter (`:free` and paid models, polite RPM throttle + tenacity retries + 429 failover)
  - Adaption Labs (`adaption>=0.19.0` Responses API + live model discovery + AutoScientist)
  - Perplexity Orchestrator API (`https://api.perplexity.ai/orchestrator/v1`, 1 RPS throttle +
    429 Retry-After pause + free-promo guard for `deepseek-v4.1-flash` & `glm-5.3-flash`)
  - Local `llama` OpenAI-compatible server (`http://localhost:9931`, strictly last-resort only)
  - Deterministic mock backend for offline unit tests
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import re
import threading
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
from dotenv import load_dotenv
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

ROOT = Path(__file__).resolve().parents[2]
THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)
PERPLEXITY_ORCHESTRATOR_BASE_URL = "https://api.perplexity.ai/orchestrator/v1"
# Promo-free models on Perplexity Orchestrator API (Dec 3-15, 2026)
PERPLEXITY_FREE_MODELS: frozenset[str] = frozenset(
    {
        "perplexity/deepseek-v4.1-flash",
        "perplexity/glm-5.3-flash",
    }
)


class BudgetExceededError(RuntimeError):
    """Raised before dispatching a call that would breach `SPRINT_MAX_BUDGET_USD`."""


class TransientAPIError(RuntimeError):
    """Retryable upstream HTTP 429 / 5xx error."""


class ModelUnavailableError(RuntimeError):
    """Non-retryable model-level failure (404 / model-specific 400) -> failover candidate."""


@dataclass(frozen=True)
class ModelSpec:
    """Explicit routing target for a model role (with optional ordered 429 fallbacks)."""

    role: str
    provider: str  # openrouter | adaption | perplexity | local_llama | mock
    model_id: str
    fallback_model_ids: tuple[str, ...] = ()
    input_cost_per_m: float = 0.0
    output_cost_per_m: float = 0.0


def extract_model_entries(payload: Any) -> list[dict[str, Any]]:
    """Extract normalized model dicts from OpenAI/Adaption JSON payloads of any list shape."""
    raw_items: Any = []
    if isinstance(payload, list):
        raw_items = payload
    elif isinstance(payload, dict):
        for key in ("data", "models", "items", "results"):
            val = payload.get(key)
            if isinstance(val, list):
                raw_items = val
                break
    entries: list[dict[str, Any]] = []
    for item in raw_items:
        if isinstance(item, str) and item.strip():
            entries.append({"id": item.strip()})
        elif isinstance(item, dict):
            mid = str(item.get("id") or item.get("model") or item.get("name") or "").strip()
            if mid:
                entries.append({**item, "id": mid})
    return entries


def _fetch_adaption_raw_json(call: Any) -> tuple[list[dict[str, Any]], str | None, str]:
    """Invoke an Adaption `with_raw_response` call safely, returning (entries, error, preview)."""
    try:
        raw_resp = call()
        http_resp = getattr(raw_resp, "http_response", raw_resp)
        status = getattr(http_resp, "status_code", None)
        body_text = getattr(http_resp, "text", "") or ""
        try:
            payload = http_resp.json()
        except Exception:
            payload = None
        entries = extract_model_entries(payload)
        preview = body_text.replace("\n", " ").strip()[:220]
        if status and int(status) >= 400:
            return [], f"HTTP {status}: {preview}", preview
        return entries, None, preview
    except Exception as exc:
        return [], f"{type(exc).__name__}: {str(exc).splitlines()[0][:200]}", ""


def discover_adaption_models(api_key: str | None = None) -> dict[str, Any]:
    """Discover Adaption Labs responses, hosted, and AutoScientist trainable base models."""
    load_dotenv(ROOT / ".env")
    key = (api_key or os.getenv("ADAPTION_API_KEY", "")).strip()
    if not key:
        return {
            "ok": False,
            "error": "ADAPTION_API_KEY unset",
            "all_models": [],
            "hosted_models": [],
            "autoscientist_models": [],
            "errors": {},
            "previews": {},
        }

    import adaption

    client = adaption.Adaption(api_key=key, timeout=20.0)
    errors: dict[str, str] = {}
    previews: dict[str, str] = {}
    results: dict[str, list[dict[str, Any]]] = {}

    endpoints = (
        ("models_all", lambda: client.models.with_raw_response.list()),
        ("models_hosted", lambda: client.models.with_raw_response.list(type="hosted")),
        ("autoscientist_models", lambda: client.autoscientist.with_raw_response.list_models()),
    )
    for name, fn in endpoints:
        entries, err, preview = _fetch_adaption_raw_json(fn)
        results[name] = entries
        if err:
            errors[name] = err
        if preview:
            previews[name] = preview

    if not results["autoscientist_models"] and hasattr(client, "training_models"):
        entries, err, preview = _fetch_adaption_raw_json(
            lambda: client.training_models.with_raw_response.list()
        )
        if entries:
            results["autoscientist_models"] = entries
        elif err:
            errors["training_models"] = err
        if preview:
            previews.setdefault("training_models", preview)

    return {
        "ok": True,
        "sdk_version": getattr(adaption, "__version__", "unknown"),
        "all_models": results["models_all"],
        "hosted_models": results["models_hosted"],
        "autoscientist_models": results["autoscientist_models"],
        "errors": errors,
        "previews": previews,
    }


def _is_zero_priced_perplexity_model(entry: dict[str, Any]) -> bool:
    mid = str(entry.get("id", "")).strip()
    if mid in PERPLEXITY_FREE_MODELS:
        return True
    pricing = entry.get("pricing")
    if isinstance(pricing, dict):
        try:
            return float(pricing.get("input", 1)) == 0.0 and float(pricing.get("output", 1)) == 0.0
        except (TypeError, ValueError):
            return False
    return False


def discover_perplexity_models(api_key: str | None = None) -> dict[str, Any]:
    """Discover active models and promo-free entries on Perplexity Orchestrator API."""
    load_dotenv(ROOT / ".env")
    key = (api_key or os.getenv("PERPLEXITY_API_KEY", "")).strip()
    base_url = os.getenv("PERPLEXITY_BASE_URL", PERPLEXITY_ORCHESTRATOR_BASE_URL).rstrip("/")
    if not key:
        return {
            "ok": False,
            "base_url": base_url,
            "error": "PERPLEXITY_API_KEY unset",
            "all_models": [],
            "free_models": [],
        }

    headers = {"Authorization": f"Bearer {key}"}
    try:
        with httpx.Client(timeout=20.0) as client:
            resp = client.get(f"{base_url}/models", headers=headers)
            resp.raise_for_status()
            entries = extract_model_entries(resp.json())
        free_entries = [e for e in entries if _is_zero_priced_perplexity_model(e)]
        return {
            "ok": True,
            "base_url": base_url,
            "error": None,
            "all_models": entries,
            "free_models": free_entries,
        }
    except Exception as exc:
        return {
            "ok": False,
            "base_url": base_url,
            "error": f"{type(exc).__name__}: {str(exc).splitlines()[0][:200]}",
            "all_models": [],
            "free_models": [],
        }


@dataclass
class CompletionRecord:
    """Structured telemetry & response for a single LLM inference call."""

    cache_key: str
    provider: str
    model_id: str
    raw_text: str
    parsed_json: dict[str, Any] | list[Any] | None
    valid_json: bool
    prompt_tokens: int
    completion_tokens: int
    cost_usd: float
    latency_s: float
    cached: bool


def _step_json_string(ch: str, esc: bool) -> tuple[bool, bool]:
    if esc:
        return True, False
    if ch == "\\":
        return True, True
    if ch == '"':
        return False, False
    return True, False


def _repair_closing_brackets(text: str) -> str:
    """Repair omitted closing `]`/`}` (e.g. `deepseek-v4-flash` emitting `...}}` for `..."}]}`)."""
    out: list[str] = []
    stack: list[str] = []
    in_str = False
    esc = False
    pairs = {"{": "}", "[": "]"}
    for ch in text:
        if in_str:
            out.append(ch)
            in_str, esc = _step_json_string(ch, esc)
        elif ch == '"':
            in_str = True
            out.append(ch)
        elif ch in pairs:
            stack.append(pairs[ch])
            out.append(ch)
        elif ch in {"}", "]"}:
            while stack and stack[-1] != ch and ch in stack:
                out.append(stack.pop())
            if stack and stack[-1] == ch:
                stack.pop()
            out.append(ch)
        else:
            out.append(ch)
    return "".join(out) if not in_str and not stack else text


def extract_json_payload(raw_text: str) -> tuple[dict[str, Any] | list[Any] | None, bool]:
    """Extract JSON from raw LLM text (handling `<think>` tags, fences & omitted `]`/`}`)."""
    cleaned = THINK_BLOCK_RE.sub("", raw_text).strip()
    candidates = [match.group(1).strip() for match in JSON_FENCE_RE.finditer(cleaned)]
    candidates.append(cleaned)

    # Also try outermost balanced `{...}` or `[...]` slice if prose wraps the JSON
    for open_ch, close_ch in (("{", "}"), ("[", "]")):
        lo = cleaned.find(open_ch)
        hi = cleaned.rfind(close_ch)
        if lo != -1 and hi > lo:
            candidates.append(cleaned[lo : hi + 1])

    for candidate in candidates:
        if not candidate:
            continue
        for attempt_str in (candidate, _repair_closing_brackets(candidate)):
            try:
                parsed = json.loads(attempt_str)
                if isinstance(parsed, (dict, list)):
                    return parsed, True
            except json.JSONDecodeError:
                continue
    return None, False


class LLMClient:
    """Resilient, cost-capped LLM client with content-addressed disk cache."""

    def __init__(
        self,
        run_dir: Path,
        cache_dir: Path | None = None,
        use_cache: bool = True,
        max_budget_usd: float | None = None,
        warn_budget_usd: float | None = None,
        openrouter_rpm: int = 18,
        perplexity_rps: float | None = None,
        allow_paid_perplexity: bool | None = None,
        allow_fallbacks: bool = True,
    ) -> None:
        load_dotenv(ROOT / ".env")
        self.run_dir = run_dir
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.ledger_path = self.run_dir / "ledger.jsonl"
        self.cache_dir = cache_dir or (ROOT / "results" / "cache")
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.use_cache = use_cache

        self.max_budget_usd = (
            max_budget_usd
            if max_budget_usd is not None
            else float(os.getenv("SPRINT_MAX_BUDGET_USD", "60.0"))
        )
        self.warn_budget_usd = (
            warn_budget_usd
            if warn_budget_usd is not None
            else float(os.getenv("SPRINT_WARN_BUDGET_USD", "45.0"))
        )
        # Restore cumulative spend from a prior invocation of the same run so the
        # hard cap applies across CLI invocations, not just within one process.
        self.total_spend_usd = 0.0
        if self.ledger_path.exists():
            try:
                last_line = self.ledger_path.read_text(encoding="utf-8").strip().splitlines()[-1]
                self.total_spend_usd = float(json.loads(last_line).get("cumulative_spend_usd", 0.0))
            except (IndexError, json.JSONDecodeError, ValueError):
                self.total_spend_usd = 0.0
        self._warned_budget = False
        self._min_or_interval = 60.0 / max(1, openrouter_rpm)
        self._last_or_call_ts = 0.0
        eff_pplx_rps = (
            perplexity_rps
            if perplexity_rps is not None
            else float(os.getenv("PERPLEXITY_RPS", "0.9"))
        )
        self._min_pplx_interval = 1.0 / max(0.05, eff_pplx_rps)
        self._last_pplx_call_ts = 0.0
        self._pplx_pause_until = 0.0
        self.allow_paid_perplexity = (
            allow_paid_perplexity
            if allow_paid_perplexity is not None
            else os.getenv("PERPLEXITY_ALLOW_PAID", "").strip().lower() in {"1", "true", "yes"}
        )
        self._mock_responses: list[str | dict[str, Any]] = []
        self._lock = threading.RLock()
        self._returned = threading.local()
        self._adaption_sdk: Any = None
        self._adaption_pause_until = 0.0
        self.allow_fallbacks = allow_fallbacks

    def set_mock_responses(self, responses: list[str | dict[str, Any]]) -> None:
        """Queue deterministic raw responses for offline unit tests.

        Entries may be plain response text or dicts with explicit telemetry:
        {"text": ..., "prompt_tokens": ..., "completion_tokens": ..., "cost_usd": ...}.
        """
        self._mock_responses = list(responses)

    def _compute_cache_key(
        self,
        spec: ModelSpec,
        system_prompt: str,
        user_prompt: str,
        temperature: float,
        max_tokens: int,
        call_tag: str,
    ) -> str:
        payload = json.dumps(
            {
                "provider": spec.provider,
                "model_id": spec.model_id,
                "system": system_prompt,
                "user": user_prompt,
                "temperature": temperature,
                "max_tokens": max_tokens,
                "call_tag": call_tag,
            },
            sort_keys=True,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def _check_budget_guard(self, est_next_usd: float = 0.05) -> None:
        with self._lock:
            if self.total_spend_usd + est_next_usd > self.max_budget_usd:
                raise BudgetExceededError(
                    f"Spend ${self.total_spend_usd:.2f} + est ${est_next_usd:.2f} "
                    f"exceeds hard cap ${self.max_budget_usd:.2f}"
                )
            if not self._warned_budget and self.total_spend_usd >= self.warn_budget_usd:
                self._warned_budget = True
                print(f"[BUDGET WARN] Cumulative spend reached ${self.total_spend_usd:.2f}")

    def _throttle_openrouter(self) -> None:
        # Reserve the next slot under the lock, then sleep outside it so
        # concurrent callers get spaced-out slots instead of piling up.
        with self._lock:
            slot = max(time.monotonic(), self._last_or_call_ts + self._min_or_interval)
            self._last_or_call_ts = slot
        delay = slot - time.monotonic()
        if delay > 0:
            time.sleep(delay)

    @retry(
        retry=retry_if_exception_type(TransientAPIError),
        wait=wait_exponential(multiplier=2, min=4, max=60),
        stop=stop_after_attempt(6),
        reraise=True,
    )
    def _call_openrouter(
        self,
        model_id: str,
        spec: ModelSpec,
        system_prompt: str,
        user_prompt: str,
        temperature: float,
        max_tokens: int,
    ) -> tuple[str, int, int, float]:
        if not model_id.endswith(":free"):
            raise ModelUnavailableError(f"OpenRouter model {model_id} blocked: free-only policy")
        api_key = os.getenv("OPENROUTER_API_KEY", "").strip()
        if not api_key:
            raise RuntimeError("OPENROUTER_API_KEY missing in environment/.env")
        self._throttle_openrouter()
        body: dict[str, Any] = {
            "model": model_id,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "reasoning": {"max_tokens": min(512, max(128, max_tokens // 6))},
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        headers = {
            "Authorization": f"Bearer {api_key}",
            "HTTP-Referer": "https://github.com/vikramwish/sl5-ec-falsify",
            "X-Title": "SL5-EC-Falsify Research Harness",
        }
        timeout_s = max(65.0, max_tokens / 60.0)
        try:
            with httpx.Client(timeout=timeout_s) as client:
                resp = client.post(
                    "https://openrouter.ai/api/v1/chat/completions",
                    headers=headers,
                    json=body,
                )
                if resp.status_code == 400 and "reasoning" in resp.text.lower():
                    body_no_reason = {k: v for k, v in body.items() if k != "reasoning"}
                    resp = client.post(
                        "https://openrouter.ai/api/v1/chat/completions",
                        headers=headers,
                        json=body_no_reason,
                    )
        except httpx.TimeoutException as exc:
            raise TransientAPIError(
                f"OpenRouter timeout (>{timeout_s:.0f}s) on {model_id}"
            ) from exc
        if resp.status_code in {429, 500, 502, 503, 504}:
            raise TransientAPIError(f"OpenRouter HTTP {resp.status_code}: {resp.text[:240]}")
        if resp.status_code == 404 or (resp.status_code == 400 and "model" in resp.text.lower()):
            raise ModelUnavailableError(f"OpenRouter HTTP {resp.status_code}: {resp.text[:240]}")
        resp.raise_for_status()
        data = resp.json()
        choices = data.get("choices") or []
        content = choices[0]["message"].get("content", "") if choices else ""
        usage = data.get("usage") or {}
        in_tok = int(usage.get("prompt_tokens", 0))
        out_tok = int(usage.get("completion_tokens", 0))
        reported_cost = usage.get("cost")
        if reported_cost is not None:
            cost = float(reported_cost)
        else:
            cost = (in_tok * spec.input_cost_per_m + out_tok * spec.output_cost_per_m) / 1e6
        return content or "", in_tok, out_tok, cost

    def _call_local_llama_last_resort(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float,
        max_tokens: int,
    ) -> tuple[str, str, int, int, float]:
        """Last-resort OpenAI-compatible local llama server (ONLY if all cloud routes fail)."""
        base_url = os.getenv("LOCAL_LLAMA_BASE_URL", "http://localhost:9931").rstrip("/")
        body = {
            "model": "local-llama",
            "temperature": temperature,
            "max_tokens": max_tokens,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        with httpx.Client(timeout=240.0) as client:
            resp = client.post(f"{base_url}/v1/chat/completions", json=body)
        resp.raise_for_status()
        data = resp.json()
        choices = data.get("choices") or []
        content = choices[0]["message"].get("content", "") if choices else ""
        usage = data.get("usage") or {}
        in_tok = int(usage.get("prompt_tokens", 0))
        out_tok = int(usage.get("completion_tokens", 0))
        model_name = str(data.get("model") or f"local_llama@{base_url}")
        return model_name, content or "", in_tok, out_tok, 0.0

    def _dispatch_openrouter_with_fallback(
        self,
        spec: ModelSpec,
        system_prompt: str,
        user_prompt: str,
        temperature: float,
        max_tokens: int,
    ) -> tuple[str, str, int, int, float]:
        candidates = (
            (spec.model_id, *spec.fallback_model_ids) if self.allow_fallbacks else (spec.model_id,)
        )
        last_exc: Exception | None = None
        for idx, model_id in enumerate(candidates):
            try:
                raw, in_tok, out_tok, cost = self._call_openrouter(
                    model_id, spec, system_prompt, user_prompt, temperature, max_tokens
                )
                return model_id, raw, in_tok, out_tok, cost
            except (TransientAPIError, ModelUnavailableError) as exc:
                last_exc = exc
                if idx + 1 < len(candidates):
                    nxt = candidates[idx + 1]
                    print(
                        f"    [429 FAILOVER] {model_id} rate-limited -> switching to {nxt}",
                        flush=True,
                    )
        # Only invoke local llama server as an absolute last resort when all cloud models fail
        if os.getenv("LOCAL_LLAMA_BASE_URL", "").strip() and spec.fallback_model_ids:
            base_url = os.getenv("LOCAL_LLAMA_BASE_URL", "").strip()
            print(f"    [LAST RESORT] All cloud fallbacks exhausted -> {base_url}", flush=True)
            try:
                return self._call_local_llama_last_resort(
                    system_prompt, user_prompt, temperature, max_tokens
                )
            except Exception as local_exc:
                print(f"    [LAST RESORT FAILED] {local_exc}", flush=True)
        if last_exc is not None:
            raise last_exc
        raise TransientAPIError("All OpenRouter fallback models failed")

    def _call_ollama(
        self,
        spec: ModelSpec,
        system_prompt: str,
        user_prompt: str,
        temperature: float,
        max_tokens: int,
    ) -> tuple[str, int, int, float]:
        base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")
        body = {
            "model": spec.model_id,
            "stream": False,
            "format": "json",
            "options": {"temperature": temperature, "num_predict": max_tokens},
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        with httpx.Client(timeout=240.0) as client:
            resp = client.post(f"{base_url}/api/chat", json=body)
        resp.raise_for_status()
        data = resp.json()
        content = data.get("message", {}).get("content", "")
        in_tok = int(data.get("prompt_eval_count", 0))
        out_tok = int(data.get("eval_count", 0))
        return content or "", in_tok, out_tok, 0.0

    def _adaption_client(self) -> Any:
        """Shared connection-pooled SDK client: a client per call leaked idle connections
        under concurrency. SDK retries are off so tenacity is the only retry layer."""
        import adaption

        with self._lock:
            if self._adaption_sdk is None:
                api_key = os.getenv("ADAPTION_API_KEY", "").strip()
                if not api_key:
                    raise RuntimeError("ADAPTION_API_KEY missing in environment/.env")
                self._adaption_sdk = adaption.Adaption(
                    api_key=api_key,
                    max_retries=0,
                    http_client=httpx.Client(
                        limits=httpx.Limits(max_connections=128, max_keepalive_connections=128)
                    ),
                )
            return self._adaption_sdk

    @retry(
        retry=retry_if_exception_type(TransientAPIError),
        wait=wait_exponential(multiplier=2, min=4, max=60),
        stop=stop_after_attempt(10),
        reraise=True,
    )
    def _call_adaption(
        self,
        model_id: str,
        spec: ModelSpec,
        system_prompt: str,
        user_prompt: str,
        temperature: float,
        max_tokens: int,
    ) -> tuple[str, int, int, float]:
        import adaption

        client = self._adaption_client()
        # Per-key rate limit: on 429 every thread waits out the server's Retry-After
        # (shared pause) and re-requests directly; exponential backoff on top of
        # Retry-After only wastes the quota window.
        for rl_attempt in range(12):
            with self._lock:
                pause = self._adaption_pause_until - time.monotonic()
            if pause > 0:
                time.sleep(pause)
            try:
                resp = client.responses.create(
                    model=model_id,
                    instructions=system_prompt,
                    input=user_prompt,
                    temperature=temperature,
                    max_output_tokens=max_tokens,
                    timeout=max(95.0, max_tokens / 60.0),
                )
                break
            except adaption.RateLimitError as exc:
                match = re.search(r"[Rr]etry after (\d+(?:\.\d+)?)", str(exc))
                delay = float(match.group(1)) if match else 30.0
                with self._lock:
                    self._adaption_pause_until = max(
                        self._adaption_pause_until,
                        time.monotonic() + delay + random.uniform(0, 3),
                    )
                if rl_attempt == 11:
                    raise TransientAPIError(f"Adaption rate limited on {model_id}: {exc}") from exc
            except (
                adaption.InternalServerError,
                adaption.APIConnectionError,  # includes APITimeoutError
            ) as exc:
                raise TransientAPIError(f"Adaption transient error on {model_id}: {exc}") from exc
            except (adaption.NotFoundError, adaption.BadRequestError) as exc:
                raise ModelUnavailableError(
                    f"Adaption model unavailable {model_id}: {exc}"
                ) from exc
        text = getattr(resp, "output_text", "") or ""
        self._returned.model = str(getattr(resp, "model", "") or "")
        usage = getattr(resp, "usage", None)
        in_tok = int(getattr(usage, "input_tokens", 0) or 0)
        out_tok = int(getattr(usage, "output_tokens", 0) or 0)
        cost = (in_tok * spec.input_cost_per_m + out_tok * spec.output_cost_per_m) / 1e6
        return text, in_tok, out_tok, cost

    def _dispatch_adaption_with_fallback(
        self,
        spec: ModelSpec,
        system_prompt: str,
        user_prompt: str,
        temperature: float,
        max_tokens: int,
    ) -> tuple[str, str, int, int, float]:
        candidates = (
            (spec.model_id, *spec.fallback_model_ids) if self.allow_fallbacks else (spec.model_id,)
        )
        last_exc: Exception | None = None
        for idx, model_id in enumerate(candidates):
            try:
                raw, in_tok, out_tok, cost = self._call_adaption(
                    model_id, spec, system_prompt, user_prompt, temperature, max_tokens
                )
                return model_id, raw, in_tok, out_tok, cost
            except (TransientAPIError, ModelUnavailableError) as exc:
                last_exc = exc
                if idx + 1 < len(candidates):
                    nxt = candidates[idx + 1]
                    print(
                        f"    [ADAPTION FAILOVER] {model_id} -> switching to {nxt}",
                        flush=True,
                    )
        if last_exc is not None:
            raise last_exc
        raise TransientAPIError("All Adaption fallback models failed")

    def _throttle_perplexity(self) -> None:
        """Reserve spaced slots under Perplexity Orchestrator's per-key RPS limit."""
        with self._lock:
            slot = max(
                time.monotonic(),
                self._last_pplx_call_ts + self._min_pplx_interval,
                self._pplx_pause_until,
            )
            self._last_pplx_call_ts = slot
        delay = slot - time.monotonic()
        if delay > 0:
            time.sleep(delay)

    @staticmethod
    def _extract_perplexity_usage_cost(
        usage: dict[str, Any], spec: ModelSpec
    ) -> tuple[int, int, float]:
        in_tok = int(usage.get("prompt_tokens", 0) or 0)
        out_tok = int(usage.get("completion_tokens", 0) or 0)
        reported = usage.get("cost")
        if isinstance(reported, dict):
            reported = reported.get("total_cost")
        if reported is not None:
            try:
                return in_tok, out_tok, float(reported)
            except (TypeError, ValueError):
                pass
        cost = (in_tok * spec.input_cost_per_m + out_tok * spec.output_cost_per_m) / 1e6
        return in_tok, out_tok, cost

    def _post_perplexity_with_rl_wait(
        self,
        url: str,
        headers: dict[str, str],
        body: dict[str, Any],
        model_id: str,
        timeout_s: float,
    ) -> httpx.Response:
        for rl_attempt in range(8):
            self._throttle_perplexity()
            try:
                with httpx.Client(timeout=timeout_s) as client:
                    resp = client.post(url, headers=headers, json=body)
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                raise TransientAPIError(f"Perplexity transport error on {model_id}: {exc}") from exc
            if resp.status_code != 429:
                return resp
            retry_after_raw = resp.headers.get("retry-after", "").strip()
            try:
                delay = max(0.5, float(retry_after_raw)) if retry_after_raw else 1.5
            except ValueError:
                delay = 1.5
            if delay > 5.0:
                print(
                    f"    [PERPLEXITY 429] retry-after={retry_after_raw!r}; capped at 5s",
                    flush=True,
                )
                delay = 5.0
            with self._lock:
                self._pplx_pause_until = max(
                    self._pplx_pause_until,
                    time.monotonic() + delay + random.uniform(0.05, 0.35),
                )
            if rl_attempt == 7:
                raise TransientAPIError(
                    f"Perplexity rate limited on {model_id} (HTTP 429): {resp.text[:240]}"
                )
        raise TransientAPIError(f"Perplexity rate limited on {model_id}")

    @retry(
        retry=retry_if_exception_type(TransientAPIError),
        wait=wait_exponential(multiplier=2, min=2, max=30),
        stop=stop_after_attempt(6),
        reraise=True,
    )
    def _call_perplexity(
        self,
        model_id: str,
        spec: ModelSpec,
        system_prompt: str,
        user_prompt: str,
        temperature: float,
        max_tokens: int,
    ) -> tuple[str, int, int, float]:
        if not self.allow_paid_perplexity and model_id not in PERPLEXITY_FREE_MODELS:
            raise ModelUnavailableError(
                f"Perplexity model {model_id} blocked: free-only policy "
                "(set PERPLEXITY_ALLOW_PAID=1 to enable paid models)"
            )
        api_key = os.getenv("PERPLEXITY_API_KEY", "").strip()
        if not api_key:
            raise RuntimeError("PERPLEXITY_API_KEY missing in environment/.env")

        base_url = os.getenv("PERPLEXITY_BASE_URL", PERPLEXITY_ORCHESTRATOR_BASE_URL).rstrip("/")
        # Perplexity reasoning models count `reasoning_content` inside `max_tokens`:
        # lift long-form generation calls straight to 16k on attempt 1 to avoid wasted
        # 8192-token truncation retries, and use low reasoning effort on deterministic
        # critic/mapper calls (overridable via PERPLEXITY_REASONING_EFFORT).
        eff_max_tokens = max(max_tokens, 16000) if max_tokens >= 6000 else max_tokens
        body: dict[str, Any] = {
            "model": model_id,
            "temperature": temperature,
            "max_tokens": eff_max_tokens,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        effort_env = os.getenv("PERPLEXITY_REASONING_EFFORT", "").strip().lower()
        if effort_env and effort_env != "default":
            body["reasoning_effort"] = effort_env
        elif not effort_env and temperature == 0.0 and max_tokens <= 4096:
            body["reasoning_effort"] = "low"
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }
        timeout_s = max(95.0, eff_max_tokens / 60.0)
        resp = self._post_perplexity_with_rl_wait(
            f"{base_url}/chat/completions", headers, body, model_id, timeout_s
        )
        if (
            resp.status_code == 400
            and "reasoning_effort" in body
            and "reasoning" in resp.text.lower()
        ):
            body_no_effort = {k: v for k, v in body.items() if k != "reasoning_effort"}
            resp = self._post_perplexity_with_rl_wait(
                f"{base_url}/chat/completions", headers, body_no_effort, model_id, timeout_s
            )
        if resp.status_code in {500, 502, 503, 504}:
            raise TransientAPIError(f"Perplexity HTTP {resp.status_code}: {resp.text[:240]}")
        if resp.status_code in {401, 403}:
            raise RuntimeError(f"Perplexity auth error HTTP {resp.status_code}: {resp.text[:240]}")
        if resp.status_code == 404 or (resp.status_code == 400 and "model" in resp.text.lower()):
            raise ModelUnavailableError(f"Perplexity HTTP {resp.status_code}: {resp.text[:240]}")
        resp.raise_for_status()
        data = resp.json()
        self._returned.model = str(data.get("model") or "")
        choices = data.get("choices") or []
        content = choices[0]["message"].get("content", "") if choices else ""
        in_tok, out_tok, cost = self._extract_perplexity_usage_cost(data.get("usage") or {}, spec)
        return content or "", in_tok, out_tok, cost

    def _dispatch_perplexity_with_fallback(
        self,
        spec: ModelSpec,
        system_prompt: str,
        user_prompt: str,
        temperature: float,
        max_tokens: int,
    ) -> tuple[str, str, int, int, float]:
        candidates = (
            (spec.model_id, *spec.fallback_model_ids) if self.allow_fallbacks else (spec.model_id,)
        )
        last_exc: Exception | None = None
        for idx, model_id in enumerate(candidates):
            try:
                raw, in_tok, out_tok, cost = self._call_perplexity(
                    model_id, spec, system_prompt, user_prompt, temperature, max_tokens
                )
                return model_id, raw, in_tok, out_tok, cost
            except (TransientAPIError, ModelUnavailableError) as exc:
                last_exc = exc
                if idx + 1 < len(candidates):
                    nxt = candidates[idx + 1]
                    print(
                        f"    [PERPLEXITY FAILOVER] {model_id} -> switching to {nxt}",
                        flush=True,
                    )
        if last_exc is not None:
            raise last_exc
        raise TransientAPIError("All Perplexity fallback models failed")

    def _try_load_cached(
        self, cache_path: Path, key: str, spec: ModelSpec
    ) -> CompletionRecord | None:
        if not (self.use_cache and cache_path.exists()):
            return None
        cached = json.loads(cache_path.read_text(encoding="utf-8"))
        cached_model = cached.get("model_id", spec.model_id)
        if not (self.allow_fallbacks or cached_model == spec.model_id):
            return None
        parsed, valid = extract_json_payload(cached["raw_text"])
        if not valid:
            return None
        return CompletionRecord(
            cache_key=key,
            provider=spec.provider,
            model_id=cached_model,
            raw_text=cached["raw_text"],
            parsed_json=parsed,
            valid_json=valid,
            prompt_tokens=cached["prompt_tokens"],
            completion_tokens=cached["completion_tokens"],
            cost_usd=0.0,
            latency_s=0.0,
            cached=True,
        )

    def _dispatch_provider_once(
        self,
        spec: ModelSpec,
        system_prompt: str,
        user_prompt: str,
        temperature: float,
        cur_max_tokens: int,
    ) -> tuple[str, str, int, int, float]:
        if spec.provider == "openrouter":
            return self._dispatch_openrouter_with_fallback(
                spec, system_prompt, user_prompt, temperature, cur_max_tokens
            )
        if spec.provider == "local_llama":
            return self._call_local_llama_last_resort(
                system_prompt, user_prompt, temperature, cur_max_tokens
            )
        if spec.provider == "ollama":
            raw, in_tok, out_tok, cost = self._call_ollama(
                spec, system_prompt, user_prompt, temperature, cur_max_tokens
            )
            return spec.model_id, raw, in_tok, out_tok, cost
        if spec.provider == "adaption":
            return self._dispatch_adaption_with_fallback(
                spec, system_prompt, user_prompt, temperature, cur_max_tokens
            )
        if spec.provider == "perplexity":
            return self._dispatch_perplexity_with_fallback(
                spec, system_prompt, user_prompt, temperature, cur_max_tokens
            )
        if spec.provider == "mock":
            with self._lock:
                mock = self._mock_responses.pop(0) if self._mock_responses else '{"threats": []}'
            if isinstance(mock, dict):
                raw = str(mock.get("text", ""))
                in_tok = int(mock.get("prompt_tokens", len(user_prompt) // 4))
                out_tok = int(mock.get("completion_tokens", len(raw) // 4))
                return spec.model_id, raw, in_tok, out_tok, float(mock.get("cost_usd", 0.0))
            raw = str(mock)
            return spec.model_id, raw, len(user_prompt) // 4, len(raw) // 4, 0.0
        raise ValueError(f"Unsupported provider: {spec.provider}")

    def complete(
        self,
        spec: ModelSpec,
        system_prompt: str,
        user_prompt: str,
        *,
        temperature: float = 0.7,
        max_tokens: int = 6000,
        call_tag: str = "",
        metadata: dict[str, Any] | None = None,
    ) -> CompletionRecord:
        """Execute one cached, budget-checked LLM completion and append to JSONL ledger."""
        key = self._compute_cache_key(
            spec, system_prompt, user_prompt, temperature, max_tokens, call_tag
        )
        cache_path = self.cache_dir / f"{key}.json"
        hit = self._try_load_cached(cache_path, key, spec)
        if hit is not None:
            return hit

        self._check_budget_guard()
        attempt = 0
        cur_max_tokens = max_tokens
        total_latency = 0.0
        total_cost = 0.0
        while True:
            attempt += 1
            t0 = time.monotonic()
            self._returned.model = ""
            effective_model, raw, in_tok, out_tok, cost = self._dispatch_provider_once(
                spec, system_prompt, user_prompt, temperature, cur_max_tokens
            )
            returned_model = getattr(self._returned, "model", "")
            latency = time.monotonic() - t0
            total_latency += latency

            parsed, valid = extract_json_payload(raw)
            if spec.provider != "mock" and not call_tag.startswith("probe:"):
                short_model = effective_model.split("/")[-1][:30]
                print(
                    f"    -> [{spec.provider}:{short_model}] {call_tag} | "
                    f"{latency:.1f}s | {in_tok}->{out_tok} tok | json={valid}",
                    flush=True,
                )
            ledger_entry = {
                "timestamp_utc": datetime.now(UTC).isoformat(),
                "cache_key": key,
                "role": spec.role,
                "provider": spec.provider,
                "requested_model_id": spec.model_id,
                "model_id": effective_model,
                "returned_model": returned_model,
                "call_tag": call_tag,
                "valid_json": valid,
                "prompt_tokens": in_tok,
                "completion_tokens": out_tok,
                "cost_usd": cost,
                "latency_s": round(latency, 3),
                "metadata": metadata or {},
            }
            if attempt > 1:
                ledger_entry["truncation_retry"] = True
            with self._lock:
                self.total_spend_usd += cost
                total_cost += cost
                ledger_entry["cumulative_spend_usd"] = self.total_spend_usd
                with self.ledger_path.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(ledger_entry) + "\n")

            # Silent truncation: invalid JSON while output hit the token cap ->
            # retry once with a doubled budget so reasoning models can finish.
            if (
                valid
                or attempt > 1
                or out_tok < int(0.98 * cur_max_tokens)
                or cur_max_tokens >= 16000
            ):
                break
            cur_max_tokens = min(16000, cur_max_tokens * 2)
            print(
                f"    [TRUNCATION RETRY] {call_tag} hit token cap with invalid JSON "
                f"-> retrying with max_tokens={cur_max_tokens}",
                flush=True,
            )
            self._check_budget_guard()

        record = CompletionRecord(
            cache_key=key,
            provider=spec.provider,
            model_id=effective_model,
            raw_text=raw,
            parsed_json=parsed,
            valid_json=valid,
            prompt_tokens=in_tok,
            completion_tokens=out_tok,
            cost_usd=total_cost,
            latency_s=total_latency,
            cached=False,
        )

        if valid or spec.provider == "mock":
            tmp_cache = cache_path.with_suffix(f".tmp.{threading.get_ident()}")
            tmp_cache.write_text(
                json.dumps(
                    {
                        "cache_key": key,
                        "provider": spec.provider,
                        "model_id": effective_model,
                        "returned_model": returned_model,
                        "raw_text": raw,
                        "prompt_tokens": in_tok,
                        "completion_tokens": out_tok,
                        "cost_usd": cost,
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
            os.replace(tmp_cache, cache_path)
        return record

"""OpenAI-compatible LLM client with structured JSON parsing, cost/token accounting, and bounded retries."""

from __future__ import annotations

import json
import re
import time
from typing import Any

from openai import AuthenticationError, BadRequestError, OpenAI
from pydantic import BaseModel, ConfigDict

from .config import Settings
from .schemas import Role, SciGuardError, SopStep
from .state_machine import TaskStateMachine

_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*([\s\S]*?)\s*```", re.IGNORECASE)


class LLMConfigurationError(SciGuardError):
    """Raised when .env lacks a valid LLM_API_KEY or model configuration."""


class LLMCallError(SciGuardError):
    """Raised when an LLM request fails after bounded retries."""


class LLMCallRecord(BaseModel):
    """Telemetry record for a single LLM completion call."""

    model_config = ConfigDict(extra="forbid")

    model: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    latency_sec: float = 0.0
    estimated_cost_usd: float = 0.0
    attempt: int = 1
    success: bool = True
    error: str | None = None


def estimate_cost_usd(model: str, prompt_tokens: int, completion_tokens: int) -> float:
    """Estimate USD cost conservatively from token counts."""
    m = model.lower()
    if "gpt-4o-mini" in m or "mini" in m or "flash" in m:
        in_rate, out_rate = 0.15 / 1_000_000, 0.60 / 1_000_000
    else:
        in_rate, out_rate = 2.50 / 1_000_000, 10.00 / 1_000_000
    return round(prompt_tokens * in_rate + completion_tokens * out_rate, 6)


def parse_json_object(raw_text: str) -> dict[str, Any]:
    """Extract and parse a JSON object from raw text or markdown code fences."""
    stripped = raw_text.strip()
    try:
        parsed = json.loads(stripped)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    fence_match = _JSON_FENCE_RE.search(stripped)
    if fence_match:
        candidate = fence_match.group(1).strip()
        parsed = json.loads(candidate)
        if isinstance(parsed, dict):
            return parsed

    start = stripped.find("{")
    end = stripped.rfind("}")
    if start != -1 and end > start:
        candidate = stripped[start : end + 1]
        parsed = json.loads(candidate)
        if isinstance(parsed, dict):
            return parsed

    raise json.JSONDecodeError("No valid JSON object found in LLM response", stripped, 0)


class LLMClient:
    """Real OpenAI-SDK-backed client enforcing budget accounting, audit logging, and bounded retries."""

    def __init__(self, settings: Settings | None = None, max_retries: int = 2) -> None:
        self.settings = settings or Settings.from_env()
        self.max_retries = max_retries
        api_key = self.settings.llm_api_key.strip()
        if not api_key or api_key.startswith(("sk-" + "replace", "your-openai-compatible")):
            raise LLMConfigurationError(
                "Valid LLM_API_KEY is missing in .env (still placeholder or empty). "
                "SciGuard forbids mocking LLM calls."
            )
        if not self.settings.llm_model.strip():
            raise LLMConfigurationError("LLM_MODEL must be configured in .env")

        self._client = OpenAI(
            base_url=self.settings.llm_base_url.strip() or "https://api.openai.com/v1",
            api_key=api_key,
            timeout=60.0,
        )
        self.call_history: list[LLMCallRecord] = []

    def chat_json(
        self,
        system_prompt: str,
        user_prompt: str,
        sop_step: SopStep,
        role: Role,
        state_machine: TaskStateMachine | None = None,
        temperature: float = 0.0,
        max_tokens: int = 8192,
    ) -> tuple[dict[str, Any], LLMCallRecord]:
        """Execute a real chat completion expecting a JSON object response."""
        return self.chat_messages_json(
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            sop_step=sop_step,
            role=role,
            state_machine=state_machine,
            temperature=temperature,
            max_tokens=max_tokens,
        )

    def chat_messages_json(
        self,
        messages: list[dict[str, str]],
        sop_step: SopStep | None = None,
        role: Role | None = None,
        state_machine: TaskStateMachine | None = None,
        temperature: float = 0.0,
        max_tokens: int = 8192,
    ) -> tuple[dict[str, Any], LLMCallRecord]:
        """Execute a multi-turn chat completion expecting a JSON object response."""
        last_error: str = ""
        current_messages = [dict(m) for m in messages]
        use_json_mode = True
        use_thinking_disabled = (
            "deepseek" in self.settings.llm_base_url.lower()
            or "deepseek" in self.settings.llm_model.lower()
        )

        for attempt in range(1, self.max_retries + 2):
            t0 = time.monotonic()
            try:
                kwargs: dict[str, Any] = {
                    "model": self.settings.llm_model,
                    "messages": current_messages,
                    "temperature": temperature,
                    "max_tokens": max_tokens,
                }
                if use_json_mode:
                    kwargs["response_format"] = {"type": "json_object"}
                if use_thinking_disabled:
                    kwargs["extra_body"] = {"thinking": {"type": "disabled"}}

                while True:
                    try:
                        resp = self._client.chat.completions.create(**kwargs)
                        break
                    except BadRequestError as br_exc:
                        msg = str(br_exc).lower()
                        if use_thinking_disabled and ("thinking" in msg or "extra_body" in msg):
                            use_thinking_disabled = False
                            kwargs.pop("extra_body", None)
                            continue
                        if use_json_mode and "response_format" in msg:
                            use_json_mode = False
                            kwargs.pop("response_format", None)
                            continue
                        raise
                latency = round(time.monotonic() - t0, 3)
                choice = resp.choices[0]
                content = choice.message.content or ""
                if not content.strip():
                    raise ValueError(
                        f"Empty LLM content (finish_reason={choice.finish_reason}, max_tokens={max_tokens})"
                    )
                usage = resp.usage
                p_tok = int(getattr(usage, "prompt_tokens", 0) or 0)
                c_tok = int(getattr(usage, "completion_tokens", 0) or 0)
                t_tok = int(getattr(usage, "total_tokens", p_tok + c_tok) or (p_tok + c_tok))
                cost = estimate_cost_usd(self.settings.llm_model, p_tok, c_tok)

                parsed = parse_json_object(content)
                record = LLMCallRecord(
                    model=self.settings.llm_model,
                    prompt_tokens=p_tok,
                    completion_tokens=c_tok,
                    total_tokens=t_tok,
                    latency_sec=latency,
                    estimated_cost_usd=cost,
                    attempt=attempt,
                    success=True,
                )
                self.call_history.append(record)

                if state_machine is not None:
                    state_machine.record_usage(
                        sop_step=sop_step,
                        role=role,
                        llm_calls=1,
                        wall_time_sec=latency,
                        tokens=t_tok,
                        cost_usd=cost,
                    )
                    state_machine.audit.log(
                        sop_step=sop_step,
                        role=role,
                        generation=state_machine.generation,
                        state_from=state_machine.state,
                        state_to=state_machine.state,
                        event_type="LLM_CALL_COMPLETED",
                        budget_used=state_machine.budget_used,
                        payload=record.model_dump(),
                    )
                return parsed, record

            except AuthenticationError as exc:
                latency = round(time.monotonic() - t0, 3)
                err_msg = f"AuthenticationError: {exc}"
                record = LLMCallRecord(
                    model=self.settings.llm_model,
                    latency_sec=latency,
                    attempt=attempt,
                    success=False,
                    error=err_msg,
                )
                self.call_history.append(record)
                if state_machine is not None:
                    state_machine.audit.log(
                        sop_step=sop_step,
                        role=role,
                        generation=state_machine.generation,
                        state_from=state_machine.state,
                        state_to=state_machine.state,
                        event_type="LLM_CALL_FAILED",
                        budget_used=state_machine.budget_used,
                        payload=record.model_dump(),
                    )
                raise LLMConfigurationError(f"LLM authentication failed: {exc}") from exc

            except Exception as exc:  # noqa: BLE001 - account for provider and response errors at the client boundary
                latency = round(time.monotonic() - t0, 3)
                last_error = f"{type(exc).__name__}: {exc}"
                record = LLMCallRecord(
                    model=self.settings.llm_model,
                    latency_sec=latency,
                    attempt=attempt,
                    success=False,
                    error=last_error,
                )
                self.call_history.append(record)
                if state_machine is not None:
                    state_machine.record_usage(
                        sop_step=sop_step,
                        role=role,
                        llm_calls=1,
                        wall_time_sec=latency,
                    )
                    state_machine.audit.log(
                        sop_step=sop_step,
                        role=role,
                        generation=state_machine.generation,
                        state_from=state_machine.state,
                        state_to=state_machine.state,
                        event_type="LLM_CALL_FAILED",
                        budget_used=state_machine.budget_used,
                        payload=record.model_dump(),
                    )
                if attempt <= self.max_retries:
                    if isinstance(exc, json.JSONDecodeError):
                        current_messages.append(
                            {
                                "role": "user",
                                "content": "[RETRY NOTICE] Your previous reply was not valid JSON. "
                                "Reply with ONLY a single valid JSON object.",
                            }
                        )
                    time.sleep(min(1.5 * attempt, 3.0))
                    continue

        raise LLMCallError(
            f"LLM call failed after {self.max_retries + 1} attempts for role={role.value if role else 'BASELINE'}: {last_error}"
        )

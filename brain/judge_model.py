"""Judge Model — Gemma 2 2B IT classifier for ambiguous anomaly cases.

Runs on AMD Developer Cloud (primary) or Fireworks AI API (fallback).
Only called when the rules engine returns a borderline result.
"""

from __future__ import annotations

import json
import logging
import re
from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import Deque, Dict, List, Optional

import httpx

from brain.config import config
from brain.models import VerdictLabel

logger = logging.getLogger(__name__)


@dataclass
class Verdict:
    """Result from the judge model."""
    label: VerdictLabel
    reason: str
    severity: str  # "warn" | "downgrade" | "kill"


JUDGE_PROMPT_TEMPLATE = """You are a cost anomaly detector for an AI agent system.
Given the following trace window, determine if the agent is
exhibiting anomalous behavior.

Rules of thumb:
- Cost spikes > $0.50/min are anomalous
- > 3 retries in a row is anomalous
- Same tool called > 5 times without progress is anomalous
- Token usage growing each step is suspicious

Respond with exactly one of:
- VERDICT: CLEAN | ANOMALOUS | BORDERLINE
- REASON: <one sentence explaining>
- SEVERITY: warn | downgrade | kill

Trace window (last {window_size} steps):
{steps_json}"""


class JudgeModel:
    """LLM-based judge that classifies ambiguous trace windows.

    Uses a sliding window per session and rate-limiting to avoid
    calling the model on every single step.
    """

    def __init__(self) -> None:
        self._windows: Dict[str, Deque[dict]] = defaultdict(
            lambda: deque(maxlen=config.judge.window_size)
        )
        self._last_judge_step: Dict[str, int] = {}
        self._http_client: Optional[httpx.AsyncClient] = None

    async def _get_client(self) -> httpx.AsyncClient:
        if self._http_client is None:
            self._http_client = httpx.AsyncClient(timeout=30.0)
        return self._http_client

    def add_trace(self, session_id: str, trace: dict) -> None:
        """Add a trace to the session's sliding window."""
        self._windows[session_id].append(trace)

    def should_judge(self, session_id: str, step_number: int) -> bool:
        """Rate-limit: only judge every N steps."""
        last = self._last_judge_step.get(session_id, 0)
        if step_number - last >= config.judge.rate_limit_steps:
            return True
        return False

    def mark_judged(self, session_id: str, step_number: int) -> None:
        """Record that we judged at this step number."""
        self._last_judge_step[session_id] = step_number

    def get_window(self, session_id: str) -> List[dict]:
        """Get the current sliding window for a session."""
        return list(self._windows.get(session_id, []))

    async def judge(self, session_id: str) -> Optional[Verdict]:
        """Run the judge model on the current window for a session.

        Returns None if the judge is disabled or no window data exists.
        """
        if not config.judge.enabled:
            return None

        window = self.get_window(session_id)
        if not window:
            return None

        # Build prompt
        window_size = len(window)
        steps_json = json.dumps(window, indent=2, default=str)
        prompt = JUDGE_PROMPT_TEMPLATE.format(
            window_size=window_size,
            steps_json=steps_json,
        )

        try:
            if config.judge.provider == "amd":
                return await self._judge_amd(prompt)
            else:
                return await self._judge_fireworks(prompt)
        except Exception as e:
            logger.error("Judge model inference failed: %s", e)
            return None

    async def _judge_amd(self, prompt: str) -> Optional[Verdict]:
        """Call Gemma running on AMD Developer Cloud."""
        endpoint = config.judge.amd_endpoint
        if not endpoint:
            logger.warning("AMD endpoint not configured, falling back to Fireworks")
            return await self._judge_fireworks(prompt)

        client = await self._get_client()
        try:
            resp = await client.post(
                endpoint.rstrip("/") + "/v1/chat/completions",
                json={
                    "model": config.judge.amd_model,
                    "messages": [{"role": "user", "content": prompt}],
                    "temperature": 0.1,
                    "max_tokens": 100,
                },
                headers={"Authorization": f"Bearer {config.judge.amd_api_key}"}
                if config.judge.amd_api_key
                else {},
            )
            resp.raise_for_status()
            data = resp.json()
            content = data["choices"][0]["message"]["content"]
            return self._parse_response(content)
        except Exception as e:
            logger.error("AMD inference error: %s", e)
            return None

    async def _judge_fireworks(self, prompt: str) -> Optional[Verdict]:
        """Call Gemma via Fireworks AI API."""
        api_key = config.judge.fireworks_api_key
        if not api_key:
            logger.warning("Fireworks API key not configured — judge unavailable")
            return None

        client = await self._get_client()
        try:
            resp = await client.post(
                f"{config.judge.fireworks_base_url}/chat/completions",
                json={
                    "model": config.judge.fireworks_model,
                    "messages": [{"role": "user", "content": prompt}],
                    "temperature": 0.1,
                    "max_tokens": 100,
                },
                headers={
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type": "application/json",
                },
            )
            resp.raise_for_status()
            data = resp.json()
            content = data["choices"][0]["message"]["content"]
            return self._parse_response(content)
        except Exception as e:
            logger.error("Fireworks inference error: %s", e)
            return None

    def _parse_response(self, content: str) -> Optional[Verdict]:
        """Parse the model's structured response."""
        verdict_match = re.search(r"VERDICT:\s*(CLEAN|ANOMALOUS|BORDERLINE)", content, re.IGNORECASE)
        reason_match = re.search(r"REASON:\s*(.+)", content, re.IGNORECASE)
        severity_match = re.search(r"SEVERITY:\s*(warn|downgrade|kill)", content, re.IGNORECASE)

        if not verdict_match:
            logger.warning("Could not parse verdict from judge response: %s", content)
            return None

        label_str = verdict_match.group(1).upper()
        try:
            label = VerdictLabel(label_str)
        except ValueError:
            logger.warning("Unknown verdict label: %s", label_str)
            return None

        reason = reason_match.group(1).strip() if reason_match else "Anomaly detected by judge model"
        severity = severity_match.group(1).lower() if severity_match else "warn"

        return Verdict(label=label, reason=reason, severity=severity)

    def cleanup_session(self, session_id: str) -> None:
        """Remove state for a completed/killed session."""
        self._windows.pop(session_id, None)
        self._last_judge_step.pop(session_id, None)


# Global singleton
judge_model = JudgeModel()
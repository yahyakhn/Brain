"""Rules Engine — fast, cheap anomaly detection for agent traces.

Evaluates every incoming trace against 5 rules using in-memory session state.
No GPU needed. Runs in ~1ms per trace.
"""

from __future__ import annotations

import logging
import time
from collections import defaultdict, deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Deque, Dict, List, Optional, Tuple
from uuid import UUID

from brain.config import config

logger = logging.getLogger(__name__)


# ─── Data structures ──────────────────────────────────────────────────────

@dataclass
class Alert:
    """An anomaly alert produced by a rule."""
    rule_name: str
    severity: str  # "warn" | "downgrade" | "kill"
    session_id: str
    reason: str
    suggested_action: str
    timestamp: datetime


@dataclass
class SessionTraceState:
    """Per-session state maintained by the rules engine."""
    step_count: int = 0
    last_step_time: Optional[float] = None

    # Cost spike: sliding window of (timestamp, cost)
    cost_window: Deque[Tuple[float, float]] = field(default_factory=lambda: deque(maxlen=100))

    # Retry storm
    consecutive_retries: int = 0

    # Tool loop
    last_tool_name: Optional[str] = None
    last_tool_output: Optional[str] = None
    consecutive_same_tool: int = 0
    same_tool_calls: Deque[Tuple[str, str]] = field(default_factory=lambda: deque(maxlen=20))

    # Token bloat
    last_total_tokens: Optional[int] = None
    consecutive_token_growth: int = 0

    # Escalation flag
    killed: bool = False


# ─── Rules Engine ─────────────────────────────────────────────────────────

class RulesEngine:
    """Fast pattern-based anomaly detector.

    Maintains per-session state in-memory. Resets on session end (kill/completed).
    """

    def __init__(self) -> None:
        self._sessions: Dict[str, SessionTraceState] = {}

    def get_or_create_state(self, session_id: str) -> SessionTraceState:
        if session_id not in self._sessions:
            self._sessions[session_id] = SessionTraceState()
        return self._sessions[session_id]

    def reset_session(self, session_id: str) -> None:
        """Clear state for a completed/killed session."""
        self._sessions.pop(session_id, None)

    def evaluate(
        self,
        trace: dict,
    ) -> List[Alert]:
        """Run all 5 rules against a single trace event.

        Args:
            trace: The trace event as a dict (from API payload or DB row).

        Returns:
            List of alerts that fired (empty if clean).
        """
        session_id = str(trace.get("session_id", ""))
        state = self.get_or_create_state(session_id)
        now = time.time()

        # If session is killed, short-circuit
        if state.killed:
            return []

        alerts: List[Alert] = []

        # Update common state
        state.step_count = trace.get("step_number", state.step_count + 1)
        state.last_step_time = now

        # Run each rule
        alerts.extend(self._check_cost_spike(trace, state, session_id, now))
        alerts.extend(self._check_retry_storm(trace, state, session_id))
        alerts.extend(self._check_tool_loop(trace, state, session_id))
        alerts.extend(self._check_token_bloat(trace, state, session_id))
        # Stall is checked separately via check_stalled_sessions()

        return alerts

    def check_stalled_sessions(self) -> List[Alert]:
        """Check all active sessions for stall (no step in > N seconds).

        Called periodically by a background task.
        """
        alerts: List[Alert] = []
        now = time.time()
        timeout = config.rules.stall_timeout_seconds
        threshold = config.rules.cost_spike_threshold_usd

        for session_id, state in list(self._sessions.items()):
            if state.killed:
                continue
            if state.last_step_time is None:
                continue
            elapsed = now - state.last_step_time
            if elapsed > timeout:
                alerts.append(Alert(
                    rule_name="stall",
                    severity="kill",
                    session_id=session_id,
                    reason=f"No step received for >{timeout}s in active session",
                    suggested_action="kill",
                    timestamp=datetime.now(timezone.utc),
                ))
                state.killed = True
                logger.info("STALL detected for session %s (idle %.0fs)", session_id, elapsed)

        return alerts

    def _check_cost_spike(
        self,
        trace: dict,
        state: SessionTraceState,
        session_id: str,
        now: float,
    ) -> List[Alert]:
        """Cost Spike: sum(cost_usd) over rolling 60s window > threshold."""
        threshold = config.rules.cost_spike_threshold_usd
        window = config.rules.cost_spike_window_seconds
        cost = float(trace.get("cost_usd", 0))

        # Add to sliding window
        state.cost_window.append((now, cost))

        # Remove entries older than window
        while state.cost_window and (now - state.cost_window[0][0]) > window:
            state.cost_window.popleft()

        total_cost = sum(c for _, c in state.cost_window)

        if total_cost > threshold:
            return [Alert(
                rule_name="cost_spike",
                severity="downgrade",
                session_id=session_id,
                reason=f"Cost exceeded ${threshold}/min threshold (${total_cost:.2f} in {window}s)",
                suggested_action="downgrade",
                timestamp=datetime.now(timezone.utc),
            )]
        return []

    def _check_retry_storm(
        self,
        trace: dict,
        state: SessionTraceState,
        session_id: str,
    ) -> List[Alert]:
        """Retry Storm: > N consecutive is_retry=true steps."""
        max_retries = config.rules.retry_storm_max_retries
        is_retry = trace.get("is_retry", False)

        if is_retry:
            state.consecutive_retries += 1
        else:
            state.consecutive_retries = 0

        if state.consecutive_retries > max_retries:
            # Escalate: first warn, then downgrade, then kill
            if state.consecutive_retries > max_retries + 2:
                severity = "kill"
            elif state.consecutive_retries > max_retries + 1:
                severity = "downgrade"
            else:
                severity = "warn"

            return [Alert(
                rule_name="retry_storm",
                severity=severity,
                session_id=session_id,
                reason=f"Agent retried {state.consecutive_retries} consecutive times without progress",
                suggested_action=severity,
                timestamp=datetime.now(timezone.utc),
            )]
        return []

    def _check_tool_loop(
        self,
        trace: dict,
        state: SessionTraceState,
        session_id: str,
    ) -> List[Alert]:
        """Tool Loop: same tool_name called > N times with no state change."""
        max_calls = config.rules.tool_loop_max_calls
        tool_calls = trace.get("tool_calls", [])

        if not tool_calls:
            state.consecutive_same_tool = 0
            return []

        # Use the first tool call for simplicity
        current_tool = tool_calls[0].get("tool_name", "") if isinstance(tool_calls[0], dict) else tool_calls[0].tool_name
        current_output = tool_calls[0].get("output", "") if isinstance(tool_calls[0], dict) else ""

        if current_tool == state.last_tool_name and current_output == state.last_tool_output:
            state.consecutive_same_tool += 1
        else:
            state.consecutive_same_tool = 0
            state.last_tool_name = current_tool
            state.last_tool_output = current_output

        if state.consecutive_same_tool >= max_calls:
            severity = "kill" if state.consecutive_same_tool >= max_calls + 2 else "downgrade"
            return [Alert(
                rule_name="tool_loop",
                severity=severity,
                session_id=session_id,
                reason=f"Tool '{current_tool}' called {state.consecutive_same_tool + 1} times without progress",
                suggested_action=severity,
                timestamp=datetime.now(timezone.utc),
            )]
        return []

    def _check_token_bloat(
        self,
        trace: dict,
        state: SessionTraceState,
        session_id: str,
    ) -> List[Alert]:
        """Token Bloat: tokens_in + tokens_out increasing monotonically for > N steps."""
        min_steps = config.rules.token_bloat_min_steps
        tokens_in = int(trace.get("tokens_in", 0))
        tokens_out = int(trace.get("tokens_out", 0))
        total = tokens_in + tokens_out

        if state.last_total_tokens is not None and total > state.last_total_tokens:
            state.consecutive_token_growth += 1
        else:
            state.consecutive_token_growth = 0

        state.last_total_tokens = total

        if state.consecutive_token_growth >= min_steps:
            return [Alert(
                rule_name="token_bloat",
                severity="warn",
                session_id=session_id,
                reason=f"Token usage growing for {state.consecutive_token_growth} consecutive steps",
                suggested_action="warn",
                timestamp=datetime.now(timezone.utc),
            )]
        return []


# Global singleton
rules_engine = RulesEngine()
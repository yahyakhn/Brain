"""Remediation Engine — enforces Warn → Downgrade → Kill tiers.

Called by the should-continue endpoint before every agent step.
Maintains per-session state so decisions are consistent.
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Dict, Optional
from uuid import UUID, uuid4

from brain.config import config
from brain.models import (
    ROOT_CAUSE_TAGS,
    IncidentCreate,
    RemediationAction,
    SessionStatus,
    ShouldContinueRequest,
    ShouldContinueResponse,
)
from brain.db import db

logger = logging.getLogger(__name__)


@dataclass
class RemediationState:
    """Per-session state for the remediation engine."""
    session_id: str
    warning_count: int = 0
    current_model: str = ""
    is_killed: bool = False
    is_downgraded: bool = False
    downgraded_model: Optional[str] = None


class RemediationEngine:
    """Enforces three tiers of response without breaking the agent loop.

    Tiers:
      1. Warn  — log + return warning, agent continues
      2. Downgrade — switch to cheaper model
      3. Kill  — hard-stop the session
    """

    def __init__(self) -> None:
        self._sessions: Dict[str, RemediationState] = {}

    def get_or_create_state(self, session_id: str, model: str = "") -> RemediationState:
        if session_id not in self._sessions:
            self._sessions[session_id] = RemediationState(
                session_id=session_id, current_model=model
            )
        return self._sessions[session_id]

    def reset_session(self, session_id: str) -> None:
        self._sessions.pop(session_id, None)

    async def check(self, request: ShouldContinueRequest) -> ShouldContinueResponse:
        """Evaluate whether the agent should continue for the given session.

        This is the main gate called by the Plumbing SDK before each step.
        """
        session_id_str = str(request.session_id)
        state = self.get_or_create_state(session_id_str, request.current_model)

        # If already killed, always return kill
        if state.is_killed:
            return ShouldContinueResponse(
                action=RemediationAction.kill,
                reason="Session was previously killed",
                suggested_model=None,
            )

        # If already downgraded, continue with cheaper model
        if state.is_downgraded and state.downgraded_model:
            return ShouldContinueResponse(
                action=RemediationAction.downgrade,
                reason=f"Session downgraded to {state.downgraded_model}",
                suggested_model=state.downgraded_model,
            )

        # Default: no issues yet
        return ShouldContinueResponse(
            action=RemediationAction.continue_,
            reason="No anomalies detected",
            suggested_model=None,
        )

    async def handle_alerts(
        self,
        session_id: str,
        agent_id: str,
        alerts: list,
        model_used: str,
    ) -> Optional[ShouldContinueResponse]:
        """Process alerts from the rules engine / judge and apply remediation.

        Args:
            session_id: The session ID.
            agent_id: The agent name.
            alerts: List of Alert dataclass instances from rules/judge.
            model_used: The current model the agent is using.

        Returns:
            A ShouldContinueResponse if remediation is needed, or None for no action.
        """
        if not alerts:
            return None

        state = self.get_or_create_state(session_id, model_used)

        # Pick the highest-severity alert
        severity_order = {"kill": 3, "downgrade": 2, "warn": 1}
        worst = max(alerts, key=lambda a: severity_order.get(a.severity, 0))

        # Create an incident in Supabase
        incident = IncidentCreate(
            incident_id=uuid4(),
            session_id=UUID(session_id),
            rule_name=worst.rule_name,
            severity=worst.severity,
            root_cause=worst.rule_name,
            reason=worst.reason,
            status="active",
            triggered_at=datetime.now(timezone.utc),
            cost_saved_usd=self._estimate_cost_saved(session_id),
        )
        try:
            db.insert_incident(incident)
        except Exception as e:
            logger.error("Failed to insert incident: %s", e)

        # Apply the remediation
        if worst.severity == "kill":
            state.is_killed = True
            try:
                db.update_session_status(
                    UUID(session_id),
                    SessionStatus.killed,
                    ended_at=datetime.now(timezone.utc).isoformat(),
                )
            except Exception as e:
                logger.error("Failed to update session status: %s", e)

            return ShouldContinueResponse(
                action=RemediationAction.kill,
                reason=worst.reason,
                suggested_model=None,
            )

        elif worst.severity == "downgrade":
            state.warning_count += 1
            cheap_model = self._get_downgrade_model(model_used)
            state.is_downgraded = True
            state.downgraded_model = cheap_model
            try:
                db.update_session_status(
                    UUID(session_id), SessionStatus.downgraded
                )
            except Exception as e:
                logger.error("Failed to update session status: %s", e)

            return ShouldContinueResponse(
                action=RemediationAction.downgrade,
                reason=worst.reason,
                suggested_model=cheap_model,
            )

        else:  # warn
            state.warning_count += 1
            try:
                db.update_session_status(
                    UUID(session_id), SessionStatus.warned
                )
            except Exception as e:
                logger.error("Failed to update session status: %s", e)

            # Escalate to downgrade if too many warnings
            if state.warning_count >= config.remediation.max_warnings_before_downgrade:
                cheap_model = self._get_downgrade_model(model_used)
                state.is_downgraded = True
                state.downgraded_model = cheap_model
                return ShouldContinueResponse(
                    action=RemediationAction.downgrade,
                    reason=f"Multiple warnings: {worst.reason}",
                    suggested_model=cheap_model,
                )

            return ShouldContinueResponse(
                action=RemediationAction.warn,
                reason=worst.reason,
                suggested_model=None,
            )

    def _get_downgrade_model(self, current_model: str) -> str:
        """Get the cheaper model to downgrade to."""
        return config.remediation.model_downgrade_map.get(
            current_model,
            config.remediation.model_downgrade_map["default"],
        )

    def _estimate_cost_saved(self, session_id: str) -> float:
        """Estimate cost saved by catching the anomaly early.

        Simple heuristic: assume 5 more steps at average cost of last 3 steps.
        """
        import statistics

        try:
            traces = db.get_session_traces(UUID(session_id))
            costs = [float(t.get("cost_usd", 0)) for t in traces[-3:]]
            if costs:
                avg_cost = statistics.mean(costs)
                return round(avg_cost * 5, 6)
        except Exception:
            pass
        return 0.0


# Global singleton
remediation_engine = RemediationEngine()
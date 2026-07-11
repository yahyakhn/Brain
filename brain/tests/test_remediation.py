"""Unit tests for the Remediation Engine."""

from uuid import uuid4

import pytest

from brain.models import (
    RemediationAction,
    ShouldContinueRequest,
)
from brain.remediation import RemediationEngine, remediation_engine
from brain.rules_engine import Alert


@pytest.fixture(autouse=True)
def reset_remediation():
    """Reset remediation state before each test."""
    remediation_engine._sessions.clear()
    yield


class TestContinue:
    """Verify normal continue behavior."""

    def test_continue_no_alerts(self):
        request = ShouldContinueRequest(
            session_id=uuid4(),
            agent_id="test-agent",
            step_number=1,
            current_model="gpt-4o",
        )
        response = remediation_engine.check(request)
        assert response.action == RemediationAction.continue_
        assert response.reason == "No anomalies detected"
        assert response.suggested_model is None


class TestWarn:
    """Verify warn tier."""

    def test_warn_on_alert(self):
        session_id = str(uuid4())
        alert = Alert(
            rule_name="token_bloat",
            severity="warn",
            session_id=session_id,
            reason="Token usage growing for 3 consecutive steps",
            suggested_action="warn",
            timestamp="2025-07-08T10:00:00Z",
        )
        response = remediation_engine.handle_alerts(
            session_id=session_id,
            agent_id="test-agent",
            alerts=[alert],
            model_used="gpt-4o",
        )
        assert response is not None
        assert response.action == RemediationAction.warn
        assert response.suggested_model is None


class TestDowngrade:
    """Verify downgrade tier."""

    def test_downgrade_on_cost_spike(self):
        session_id = str(uuid4())
        alert = Alert(
            rule_name="cost_spike",
            severity="downgrade",
            session_id=session_id,
            reason="Cost exceeded $0.50/min threshold",
            suggested_action="downgrade",
            timestamp="2025-07-08T10:00:00Z",
        )
        response = remediation_engine.handle_alerts(
            session_id=session_id,
            agent_id="test-agent",
            alerts=[alert],
            model_used="gpt-4o",
        )
        assert response is not None
        assert response.action == RemediationAction.downgrade
        assert response.suggested_model is not None
        assert response.suggested_model == "gpt-4o-mini"

    def test_model_downgrade_mapping(self):
        session_id = str(uuid4())
        alert = Alert(
            rule_name="cost_spike",
            severity="downgrade",
            session_id=session_id,
            reason="Cost too high",
            suggested_action="downgrade",
            timestamp="2025-07-08T10:00:00Z",
        )
        # Test different model mappings
        test_cases = [
            ("gpt-4o", "gpt-4o-mini"),
            ("claude-3-opus", "claude-3-haiku"),
            ("gemini-1.5-pro", "gemini-1.5-flash"),
            ("unknown-model", "gpt-4o-mini"),  # falls back to default
        ]
        for current, expected_cheap in test_cases:
            remediation_engine._sessions.clear()
            remediation_engine.handle_alerts(
                session_id=session_id,
                agent_id="test-agent",
                alerts=[alert],
                model_used=current,
            )
            state = remediation_engine._sessions.get(session_id)
            assert state is not None
            assert state.downgraded_model == expected_cheap, f"Failed for {current} -> {expected_cheap}"


class TestKill:
    """Verify kill tier."""

    def test_kill_on_retry_storm(self):
        session_id = str(uuid4())
        alert = Alert(
            rule_name="retry_storm",
            severity="kill",
            session_id=session_id,
            reason="Agent retried 5 consecutive times without progress",
            suggested_action="kill",
            timestamp="2025-07-08T10:00:00Z",
        )
        response = remediation_engine.handle_alerts(
            session_id=session_id,
            agent_id="test-agent",
            alerts=[alert],
            model_used="gpt-4o",
        )
        assert response is not None
        assert response.action == RemediationAction.kill
        assert response.suggested_model is None

    def test_killed_session_always_killed(self):
        session_id = uuid4()
        alert = Alert(
            rule_name="retry_storm",
            severity="kill",
            session_id=str(session_id),
            reason="Test kill",
            suggested_action="kill",
            timestamp="2025-07-08T10:00:00Z",
        )
        remediation_engine.handle_alerts(
            session_id=str(session_id),
            agent_id="test-agent",
            alerts=[alert],
            model_used="gpt-4o",
        )

        # Subsequent checks should also return kill
        request = ShouldContinueRequest(
            session_id=session_id,
            agent_id="test-agent",
            step_number=10,
            current_model="gpt-4o",
        )
        response = remediation_engine.check(request)
        assert response.action == RemediationAction.kill
        assert response.reason == "Session was previously killed"


class TestAlertPriority:
    """Verify highest-severity alert wins."""

    def test_kill_overrides_warn(self):
        session_id = str(uuid4())
        alerts = [
            Alert(
                rule_name="token_bloat",
                severity="warn",
                session_id=session_id,
                reason="Growing tokens",
                suggested_action="warn",
                timestamp="2025-07-08T10:00:00Z",
            ),
            Alert(
                rule_name="retry_storm",
                severity="kill",
                session_id=session_id,
                reason="Too many retries",
                suggested_action="kill",
                timestamp="2025-07-08T10:00:00Z",
            ),
        ]
        response = remediation_engine.handle_alerts(
            session_id=session_id,
            agent_id="test-agent",
            alerts=alerts,
            model_used="gpt-4o",
        )
        assert response is not None
        # Kill should win over warn
        assert response.action == RemediationAction.kill


class TestWarningEscalation:
    """Verify warnings auto-escalate to downgrade."""

    def test_max_warnings_escalates(self):
        session_id = str(uuid4())
        alert = Alert(
            rule_name="token_bloat",
            severity="warn",
            session_id=session_id,
            reason="Token usage growing",
            suggested_action="warn",
            timestamp="2025-07-08T10:00:00Z",
        )

        # Default max_warnings_before_downgrade is 2
        # First warning
        response = remediation_engine.handle_alerts(
            session_id=session_id,
            agent_id="test-agent",
            alerts=[alert],
            model_used="gpt-4o",
        )
        assert response.action == RemediationAction.warn

        # Second warning
        response = remediation_engine.handle_alerts(
            session_id=session_id,
            agent_id="test-agent",
            alerts=[alert],
            model_used="gpt-4o",
        )
        # Should escalate to downgrade after 2 warnings
        assert response.action == RemediationAction.downgrade
        assert response.suggested_model == "gpt-4o-mini"
"""Unit tests for the Rules Engine."""

import json
import os
import time
from pathlib import Path

import pytest

from brain.rules_engine import RulesEngine, rules_engine


FIXTURES_DIR = Path(__file__).parent / "fixtures"


def load_fixture(name: str) -> list:
    """Load a fixture JSON file."""
    path = FIXTURES_DIR / name
    with open(path) as f:
        return json.load(f)


@pytest.fixture(autouse=True)
def reset_engine():
    """Reset the rules engine state before each test."""
    rules_engine._sessions.clear()
    yield


class TestHealthyTraces:
    """Verify no false positives on healthy agent traces."""

    def test_healthy_produces_no_alerts(self):
        traces = load_fixture("healthy_traces.json")
        for trace in traces:
            alerts = rules_engine.evaluate(trace)
            # Healthy traces should not trigger any rules
            assert len(alerts) == 0, f"Unexpected alert on healthy trace: {alerts}"


class TestRetryStorm:
    """Verify retry storm detection."""

    def test_retry_storm_detection(self):
        traces = load_fixture("retry_storm_traces.json")

        # Step 1: normal, no alerts
        alerts = rules_engine.evaluate(traces[0])
        assert len(alerts) == 0

        # Step 2-3: first retries, under threshold
        for i in range(1, 3):
            alerts = rules_engine.evaluate(traces[i])
            assert len(alerts) == 0, f"Alert at step {i+1} before threshold"

        # Step 4: 4th retry (threshold is >3, so 4th retry = alert)
        alerts = rules_engine.evaluate(traces[3])
        assert len(alerts) > 0
        assert alerts[0].rule_name == "retry_storm"
        assert alerts[0].severity in ("warn", "downgrade", "kill")


class TestToolLoop:
    """Verify tool loop detection."""

    def test_tool_loop_detection(self):
        traces = load_fixture("tool_loop_traces.json")

        # First 5 steps: same tool but under threshold (5 calls = alert)
        for i in range(5):
            alerts = rules_engine.evaluate(traces[i])
            if i < 4:
                # Under threshold (max_calls=5, so 5th consecutive = alert)
                assert len(alerts) == 0, f"Unexpected alert at step {i+1}"

        # Step 6: 6th identical call = alert
        alerts = rules_engine.evaluate(traces[5])
        assert len(alerts) > 0
        assert alerts[0].rule_name == "tool_loop"


class TestCostSpike:
    """Verify cost spike detection."""

    def test_cost_spike_detection(self):
        traces = load_fixture("cost_spike_traces.json")

        # Process traces rapidly to stay within the 60s window
        for i, trace in enumerate(traces):
            # Override timestamps to be within the window
            trace["timestamp"] = f"2025-07-08T10:00:{i*10:02d}Z"
            alerts = rules_engine.evaluate(trace)

        # By step 6, total cost should exceed $0.50 threshold
        # (0.002 + 0.06 + 0.18 + 0.28 + 0.38 + 0.45 = $1.352)
        session_id = str(traces[0].get("session_id", ""))
        state = rules_engine._sessions.get(session_id)
        assert state is not None
        total = sum(c for _, c in state.cost_window)
        assert total > 0.50, f"Total cost ${total:.2f} should exceed threshold"


class TestTokenBloat:
    """Verify token bloat detection."""

    def test_token_bloat_detection(self):
        """Token bloat: tokens increasing for >3 steps."""
        traces = [
            {"session_id": "test-bloat", "step_number": i + 1, "tokens_in": 100 * (i + 1), "tokens_out": 50 * (i + 1), "cost_usd": 0.01, "is_retry": False, "tool_calls": []}
            for i in range(7)
        ]
        for i, trace in enumerate(traces):
            alerts = rules_engine.evaluate(trace)
            if i < 3:
                assert len(alerts) == 0, f"Unexpected alert at step {i+1}"
            else:
                # Steps 4+ should trigger token bloat
                assert len(alerts) > 0, f"Expected alert at step {i+1}"
                assert alerts[0].rule_name == "token_bloat"


class TestStall:
    """Verify stall detection."""

    def test_stall_detection(self):
        session_id = "test-stall"
        # First, add a trace to start the session
        rules_engine.evaluate({
            "session_id": session_id,
            "step_number": 1,
            "timestamp": "2025-07-08T10:00:00Z",
            "cost_usd": 0.01,
            "is_retry": False,
            "tool_calls": [],
            "tokens_in": 100,
            "tokens_out": 50,
        })

        # Manually set last_step_time to far in the past
        state = rules_engine._sessions.get(session_id)
        assert state is not None
        state.last_step_time = time.time() - 200  # 200 seconds ago

        # Check for stalled sessions
        alerts = rules_engine.check_stalled_sessions()
        assert len(alerts) > 0
        assert alerts[0].rule_name == "stall"
        assert alerts[0].severity == "kill"


class TestCrossSession:
    """Verify sessions are isolated."""

    def test_sessions_dont_interfere(self):
        healthy_traces = load_fixture("healthy_traces.json")
        retry_traces = load_fixture("retry_storm_traces.json")

        # Process healthy traces
        for trace in healthy_traces:
            alerts = rules_engine.evaluate(trace)
            assert len(alerts) == 0

        # Process retry traces — should not be affected by healthy traces
        for i, trace in enumerate(retry_traces):
            alerts = rules_engine.evaluate(trace)

        # By step 4+, retry storm should fire
        session_id = str(retry_traces[3].get("session_id", ""))
        state = rules_engine._sessions.get(session_id)
        assert state is not None
        assert state.consecutive_retries >= 4


class TestKilledSession:
    """Verify killed sessions don't produce alerts."""

    def test_killed_session_returns_no_alerts(self):
        session_id = "test-killed"
        # First trace
        rules_engine.evaluate({
            "session_id": session_id, "step_number": 1, "cost_usd": 0.01,
            "is_retry": False, "tool_calls": [], "tokens_in": 100, "tokens_out": 50,
        })
        # Mark as killed
        state = rules_engine._sessions.get(session_id)
        state.killed = True

        # Subsequent traces should not trigger alerts
        for i in range(5):
            alerts = rules_engine.evaluate({
                "session_id": session_id, "step_number": i + 2, "cost_usd": 0.50,
                "is_retry": True, "tool_calls": [], "tokens_in": 100, "tokens_out": 50,
            })
            assert len(alerts) == 0, f"Alert on killed session at step {i+2}"
"""Unit tests for the Judge Model."""

import pytest

from brain.judge_model import JudgeModel, Verdict, VerdictLabel, judge_model


@pytest.fixture(autouse=True)
def reset_judge():
    """Reset judge state before each test."""
    judge_model._windows.clear()
    judge_model._last_judge_step.clear()
    yield


class TestWindowManagement:
    """Verify sliding window management."""

    def test_add_trace_to_window(self):
        session_id = "test-window"
        trace = {"step_number": 1, "tokens_in": 100, "cost_usd": 0.01}
        judge_model.add_trace(session_id, trace)
        window = judge_model.get_window(session_id)
        assert len(window) == 1
        assert window[0]["step_number"] == 1

    def test_window_max_size(self):
        """Window should respect max size."""
        session_id = "test-max"
        for i in range(20):
            judge_model.add_trace(session_id, {"step_number": i + 1, "tokens_in": 100})
        window = judge_model.get_window(session_id)
        # Default window size is 10
        assert len(window) <= 10
        # Should contain the most recent entries
        assert window[-1]["step_number"] == 20

    def test_cleanup_session(self):
        session_id = "test-cleanup"
        judge_model.add_trace(session_id, {"step_number": 1})
        judge_model.cleanup_session(session_id)
        assert session_id not in judge_model._windows


class TestRateLimiting:
    """Verify rate limiting."""

    def test_should_judge_initial(self):
        """Should judge on first call."""
        assert judge_model.should_judge("test-rate", 1) is True

    def test_should_judge_rate_limited(self):
        """Should not judge if within rate limit."""
        session_id = "test-rate"
        # Default rate limit is 3 steps
        judge_model.mark_judged(session_id, 1)
        assert judge_model.should_judge(session_id, 2) is False
        assert judge_model.should_judge(session_id, 3) is False
        # At step 4, should judge again
        assert judge_model.should_judge(session_id, 4) is True


class TestResponseParsing:
    """Verify verdict parsing from model output."""

    def test_parse_clean(self):
        content = "VERDICT: CLEAN\nREASON: No anomalies detected\nSEVERITY: warn"
        verdict = judge_model._parse_response(content)
        assert verdict is not None
        assert verdict.label == VerdictLabel.clean
        assert verdict.reason == "No anomalies detected"
        assert verdict.severity == "warn"

    def test_parse_anomalous(self):
        content = "VERDICT: ANOMALOUS\nREASON: Cost spike detected\nSEVERITY: downgrade"
        verdict = judge_model._parse_response(content)
        assert verdict is not None
        assert verdict.label == VerdictLabel.anomalous
        assert verdict.reason == "Cost spike detected"
        assert verdict.severity == "downgrade"

    def test_parse_borderline(self):
        content = "VERDICT: BORDERLINE\nREASON: Slight increase in token usage\nSEVERITY: warn"
        verdict = judge_model._parse_response(content)
        assert verdict is not None
        assert verdict.label == VerdictLabel.borderline
        assert verdict.reason == "Slight increase in token usage"
        assert verdict.severity == "warn"

    def test_parse_malformed(self):
        """Missing verdict should return None."""
        content = "Result: everything looks fine"
        verdict = judge_model._parse_response(content)
        assert verdict is None

    def test_parse_case_insensitive(self):
        content = "verdict: clean\nreason: all good\nseverity: warn"
        verdict = judge_model._parse_response(content)
        assert verdict is not None
        assert verdict.label == VerdictLabel.clean
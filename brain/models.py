"""Pydantic models for the Governor Brain service."""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import List, Optional
from uuid import UUID

from pydantic import BaseModel, Field


# ─── Enums ────────────────────────────────────────────────────────────────

class Severity(str, Enum):
    warn = "warn"
    downgrade = "downgrade"
    kill = "kill"


class IncidentStatus(str, Enum):
    active = "active"
    resolved = "resolved"


class SessionStatus(str, Enum):
    active = "active"
    warned = "warned"
    downgraded = "downgraded"
    killed = "killed"
    completed = "completed"


class RemediationAction(str, Enum):
    continue_ = "continue"
    warn = "warn"
    downgrade = "downgrade"
    kill = "kill"


class VerdictLabel(str, Enum):
    clean = "CLEAN"
    anomalous = "ANOMALOUS"
    borderline = "BORDERLINE"


# ─── Tool Call ────────────────────────────────────────────────────────────

class ToolCall(BaseModel):
    tool_name: str
    input: str
    output: str
    duration_ms: int = 0
    success: bool = True


# ─── Traces ───────────────────────────────────────────────────────────────

class TraceEvent(BaseModel):
    """A single step in an agent session, pushed by the Plumbing SDK."""
    trace_id: UUID
    agent_id: str
    session_id: UUID
    step_number: int
    timestamp: datetime
    model_used: str
    tokens_in: int = 0
    tokens_out: int = 0
    cost_usd: float = 0.0
    tool_calls: List[ToolCall] = Field(default_factory=list)
    is_retry: bool = False
    parent_step_id: Optional[UUID] = None


class TraceEventResponse(BaseModel):
    """Response after ingesting a trace."""
    status: str = "ok"
    alerts: List[AlertResponse] = Field(default_factory=list)


# ─── Alerts & Incidents ───────────────────────────────────────────────────

class AlertResponse(BaseModel):
    """An alert returned to the caller after trace processing."""
    rule_name: str
    severity: Severity
    session_id: UUID
    reason: str
    suggested_action: str
    timestamp: datetime


class IncidentCreate(BaseModel):
    """Payload to create an incident row in Supabase."""
    incident_id: UUID
    session_id: UUID
    rule_name: str
    severity: Severity
    root_cause: str
    reason: str
    status: IncidentStatus = IncidentStatus.active
    triggered_at: datetime
    resolved_at: Optional[datetime] = None
    cost_saved_usd: float = 0.0


class IncidentOut(BaseModel):
    """Incident as returned to the Face dashboard."""
    incident_id: UUID
    session_id: UUID
    rule_name: str
    severity: Severity
    root_cause: str
    reason: str
    status: IncidentStatus
    triggered_at: datetime
    resolved_at: Optional[datetime] = None
    cost_saved_usd: float


class IncidentListResponse(BaseModel):
    incidents: List[IncidentOut]
    total: int


# ─── Sessions ─────────────────────────────────────────────────────────────

class SessionOut(BaseModel):
    """Session detail returned to the Face dashboard."""
    session_id: UUID
    agent_id: str
    status: SessionStatus
    total_cost_usd: float
    step_count: int
    current_model: Optional[str] = None
    started_at: datetime
    ended_at: Optional[datetime] = None
    incidents: List[IncidentOut] = Field(default_factory=list)


# ─── Remediation ──────────────────────────────────────────────────────────

class ShouldContinueRequest(BaseModel):
    """Plumbing SDK checks this before each step."""
    session_id: UUID
    agent_id: str
    step_number: int
    current_model: str


class ShouldContinueResponse(BaseModel):
    """Remediation decision returned to the Plumbing SDK."""
    action: RemediationAction
    reason: str
    suggested_model: Optional[str] = None


# ─── Metrics ──────────────────────────────────────────────────────────────

class MetricsResponse(BaseModel):
    """Aggregated summary for the Face dashboard."""
    total_sessions: int = 0
    total_cost_usd: float = 0.0
    cost_saved_usd: float = 0.0
    active_incidents: int = 0
    resolved_incidents: int = 0
    killed_sessions: int = 0
    warned_sessions: int = 0


# ─── Replay ───────────────────────────────────────────────────────────────

class ReplayResponse(BaseModel):
    status: str = "replaying"
    message: str


# ─── Health ───────────────────────────────────────────────────────────────

class HealthResponse(BaseModel):
    status: str = "ok"
    service: str = "brain"
    version: str = "0.1.0"


# ─── Root-cause tags ──────────────────────────────────────────────────────

ROOT_CAUSE_TAGS = {
    "cost_spike": "Cost exceeded ${threshold}/min threshold",
    "retry_storm": "Agent retried {count} consecutive times",
    "tool_loop": "Tool '{name}' called {count} times without progress",
    "token_bloat": "Token usage growing for {count} consecutive steps",
    "stall": "No step received for >{seconds}s in active session",
    "model_escalation": "Agent switched to more expensive model without improvement",
}
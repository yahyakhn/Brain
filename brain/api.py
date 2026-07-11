"""FastAPI application — Governor Brain REST API.

Endpoints:
  POST /api/v1/traces          — Ingest a trace from Plumbing SDK
  POST /api/v1/should-continue — Remediation gate (SDK calls before each step)
  GET  /api/v1/metrics         — Summary stats for Face dashboard
  GET  /api/v1/incidents       — Incident feed for Face dashboard
  GET  /api/v1/sessions/{id}   — Session detail for Face dashboard
  POST /api/v1/sessions/{id}/replay — Demo replay mode
  GET  /health                 — Health check
"""

from __future__ import annotations

import asyncio
import logging
from datetime import datetime, timezone
from typing import Dict, List, Optional
from uuid import UUID, uuid4

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from brain.config import config
from brain.db import db
from brain.judge_model import JudgeModel, VerdictLabel, judge_model
from brain.models import (
    AlertResponse,
    HealthResponse,
    IncidentListResponse,
    IncidentOut,
    IncidentStatus,
    MetricsResponse,
    RemediationAction,
    ReplayResponse,
    SessionOut,
    SessionStatus,
    ShouldContinueRequest,
    ShouldContinueResponse,
    TraceEvent,
    TraceEventResponse,
)
from brain.remediation import RemediationEngine, remediation_engine
from brain.rules_engine import Alert, RulesEngine, rules_engine

logger = logging.getLogger(__name__)

# ─── App Setup ────────────────────────────────────────────────────────────

app = FastAPI(
    title="Governor Brain",
    description="Autonomous cost governor for agentic AI — detects anomalies and enforces remediation in real-time.",
    version="0.1.0",
    docs_url="/docs",
)

# CORS — allow Face dashboard (different origin)
app.add_middleware(
    CORSMiddleware,
    allow_origins=config.cors_origins.split(",") if config.cors_origins != "*" else ["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ─── In-memory replay state ───────────────────────────────────────────────

replay_tasks: Dict[str, asyncio.Task] = {}

# Pre-recorded demo scenarios (loaded on demand)
DEMO_SCENARIOS: Dict[str, List[dict]] = {}


def load_demo_scenarios() -> None:
    """Load pre-recorded demo scenario fixtures."""
    import json
    import os

    fixtures_dir = os.path.join(os.path.dirname(__file__), "tests", "fixtures")
    scenario_map = {
        "healthy-agent": "healthy_traces.json",
        "retry-storm": "retry_storm_traces.json",
        "tool-loop": "tool_loop_traces.json",
        "cost-spike": "cost_spike_traces.json",
    }
    for scenario_name, filename in scenario_map.items():
        filepath = os.path.join(fixtures_dir, filename)
        try:
            with open(filepath) as f:
                DEMO_SCENARIOS[scenario_name] = json.load(f)
            logger.info("Loaded demo scenario: %s (%d steps)", scenario_name, len(DEMO_SCENARIOS[scenario_name]))
        except FileNotFoundError:
            logger.warning("Demo fixture not found: %s", filepath)


# ─── Background Tasks ────────────────────────────────────────────────────

async def stall_checker_loop() -> None:
    """Periodically check for stalled sessions."""
    while True:
        try:
            alerts = rules_engine.check_stalled_sessions()
            for alert in alerts:
                logger.info("Stall alert: %s", alert)
                await remediation_engine.handle_alerts(
                    session_id=alert.session_id,
                    agent_id="",
                    alerts=[alert],
                    model_used="",
                )
        except Exception as e:
            logger.error("Stall checker error: %s", e)
        await asyncio.sleep(30)  # check every 30 seconds


@app.on_event("startup")
async def startup() -> None:
    """Start background tasks on app boot."""
    load_demo_scenarios()
    asyncio.create_task(stall_checker_loop())
    logger.info("Brain service started — stall checker running every 30s")


# ─── Helper Functions ────────────────────────────────────────────────────

def _alert_to_response(alert: Alert) -> AlertResponse:
    return AlertResponse(
        rule_name=alert.rule_name,
        severity=alert.severity,
        session_id=UUID(alert.session_id),
        reason=alert.reason,
        suggested_action=alert.suggested_action,
        timestamp=alert.timestamp,
    )


async def _process_trace_pipeline(trace: TraceEvent) -> List[AlertResponse]:
    """Run the two-tier detection pipeline on a trace.

    1. Rules Engine (fast path)
    2. Judge Model (slow path, only for ambiguous cases)
    3. Remediation (if anomaly found)
    """
    trace_dict = trace.model_dump(mode="json")
    session_id_str = str(trace.session_id)

    # Step 1: Rules Engine
    alerts = rules_engine.evaluate(trace_dict)
    rule_alert_responses = [_alert_to_response(a) for a in alerts]

    # Step 2: Judge Model (if rules didn't fire a clear violation)
    should_judge = not alerts or all(a.severity == "warn" for a in alerts)
    if should_judge:
        judge_model.add_trace(session_id_str, trace_dict)
        if judge_model.should_judge(session_id_str, trace.step_number):
            judge_model.mark_judged(session_id_str, trace.step_number)
            verdict = await judge_model.judge(session_id_str)
            if verdict and verdict.label in (VerdictLabel.anomalous, VerdictLabel.borderline):
                judge_alert = Alert(
                    rule_name="judge_model",
                    severity=verdict.severity,
                    session_id=session_id_str,
                    reason=verdict.reason,
                    suggested_action=verdict.severity,
                    timestamp=datetime.now(timezone.utc),
                )
                alerts.append(judge_alert)
                rule_alert_responses.append(_alert_to_response(judge_alert))
                logger.info("Judge confirmed anomaly for session %s: %s", session_id_str, verdict.reason)

    # Step 3: Remediation
    if alerts:
        remediate_response = await remediation_engine.handle_alerts(
            session_id=session_id_str,
            agent_id=trace.agent_id,
            alerts=alerts,
            model_used=trace.model_used,
        )
        if remediate_response:
            logger.info(
                "Remediation for session %s: action=%s reason=%s",
                session_id_str,
                remediate_response.action.value,
                remediate_response.reason,
            )

    return rule_alert_responses


# ─── Routes ───────────────────────────────────────────────────────────────

@app.get("/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    return HealthResponse()


@app.post("/api/v1/traces", response_model=TraceEventResponse)
async def ingest_trace(trace: TraceEvent) -> TraceEventResponse:
    """Ingest a trace event from the Plumbing SDK.

    Runs the detection pipeline and returns any alerts that fired.
    """
    # Log trace to Supabase
    try:
        db.insert_trace(trace)
    except Exception as e:
        logger.warning("Failed to insert trace to Supabase: %s", e)

    # Process through detection pipeline
    alerts = await _process_trace_pipeline(trace)

    # Upsert session in Supabase
    try:
        db.upsert_session(trace.session_id, {
            "agent_id": trace.agent_id,
            "status": "active",
            "total_cost_usd": trace.cost_usd,
            "step_count": trace.step_number,
            "current_model": trace.model_used,
            "started_at": trace.timestamp.isoformat(),
        })
    except Exception as e:
        logger.warning("Failed to upsert session: %s", e)

    return TraceEventResponse(status="ok", alerts=alerts)


@app.post("/api/v1/should-continue", response_model=ShouldContinueResponse)
async def should_continue(request: ShouldContinueRequest) -> ShouldContinueResponse:
    """Remediation gate — Plumbing SDK calls this before each step.

    Returns whether the agent should continue, be warned, downgraded, or killed.
    """
    return await remediation_engine.check(request)


@app.get("/api/v1/metrics", response_model=MetricsResponse)
async def get_metrics() -> MetricsResponse:
    """Aggregated summary stats for the Face dashboard."""
    try:
        return db.get_metrics()
    except Exception as e:
        logger.warning("Failed to get metrics from Supabase: %s", e)
        # Return empty metrics as fallback
        return MetricsResponse()


@app.get("/api/v1/incidents", response_model=IncidentListResponse)
async def get_incidents(
    status: Optional[str] = Query(None, regex="^(active|resolved)?$"),
    limit: int = Query(20, ge=1, le=100),
    offset: int = Query(0, ge=0),
) -> IncidentListResponse:
    """Paginated incident feed for the Face dashboard."""
    try:
        incident_status = IncidentStatus(status) if status else None
        data = db.get_incidents(
            status=incident_status,
            limit=limit,
            offset=offset,
        )
        incidents = [IncidentOut(**row) for row in data]
        return IncidentListResponse(incidents=incidents, total=len(incidents))
    except Exception as e:
        logger.warning("Failed to get incidents: %s", e)
        return IncidentListResponse(incidents=[], total=0)


@app.get("/api/v1/sessions/{session_id}", response_model=SessionOut)
async def get_session(session_id: UUID) -> SessionOut:
    """Session detail with incidents for the Face dashboard."""
    try:
        session_data = db.get_session(session_id)
        if not session_data:
            raise HTTPException(status_code=404, detail="Session not found")

        incidents_data = db.get_session_incidents(session_id)
        incidents = [IncidentOut(**row) for row in incidents_data]

        return SessionOut(
            session_id=UUID(session_data["session_id"]),
            agent_id=session_data.get("agent_id", ""),
            status=SessionStatus(session_data.get("status", "active")),
            total_cost_usd=float(session_data.get("total_cost_usd", 0)),
            step_count=int(session_data.get("step_count", 0)),
            current_model=session_data.get("current_model"),
            started_at=session_data.get("started_at", datetime.now(timezone.utc)),
            ended_at=session_data.get("ended_at"),
            incidents=incidents,
        )
    except HTTPException:
        raise
    except Exception as e:
        logger.error("Failed to get session: %s", e)
        raise HTTPException(status_code=500, detail="Internal server error")


@app.post("/api/v1/sessions/{session_id}/replay", response_model=ReplayResponse)
async def replay_session(session_id: UUID) -> ReplayResponse:
    """Replay a pre-recorded demo scenario.

    The Face dashboard calls this to trigger a deterministic demo.
    Scenario is inferred from the session_id (or a query param in production).
    """
    session_id_str = str(session_id)

    # Cancel any existing replay for this session
    if session_id_str in replay_tasks:
        replay_tasks[session_id_str].cancel()

    # Find which scenario matches this session_id
    # In practice, the Face dashboard passes the scenario name as the session_id
    scenario = None
    for scenario_name, traces in DEMO_SCENARIOS.items():
        if scenario_name in session_id_str:
            scenario = traces
            break

    if not scenario and DEMO_SCENARIOS:
        # Default to the first available scenario
        scenario = next(iter(DEMO_SCENARIOS.values()))

    if not scenario:
        return ReplayResponse(
            status="error",
            message="No demo scenarios loaded. Create fixtures in brain/tests/fixtures/",
        )

    async def _replay_loop() -> None:
        """Inject traces one by one with a delay so the dashboard updates in real-time."""
        for trace_data in scenario:
            # Check if cancelled
            if session_id_str in replay_tasks and replay_tasks[session_id_str].cancelled():
                break

            # Override session_id in the trace data
            trace_data["session_id"] = session_id_str
            trace_event = TraceEvent(**trace_data)

            # Process through pipeline
            try:
                db.insert_trace(trace_event)
                await _process_trace_pipeline(trace_event)
            except Exception as e:
                logger.error("Replay error: %s", e)

            # Wait between steps (configurable, default 500ms)
            await asyncio.sleep(0.5)

        replay_tasks.pop(session_id_str, None)

    replay_tasks[session_id_str] = asyncio.create_task(_replay_loop())

    return ReplayResponse(
        status="replaying",
        message=f"Replaying demo scenario for session {session_id_str}",
    )


# ─── Entry point ──────────────────────────────────────────────────────────

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "brain.api:app",
        host=config.host,
        port=config.port,
        log_level=config.log_level,
        reload=True,
    )
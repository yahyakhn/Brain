"""Supabase / PostgreSQL client for the Governor Brain service."""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional
from uuid import UUID

from supabase import Client, create_client

from brain.config import config
from brain.models import (
    IncidentCreate,
    IncidentOut,
    IncidentStatus,
    MetricsResponse,
    SessionOut,
    SessionStatus,
    TraceEvent,
)

logger = logging.getLogger(__name__)


class DatabaseClient:
    """Thin wrapper around Supabase client for trace store operations."""

    def __init__(self) -> None:
        self._client: Optional[Client] = None

    @property
    def client(self) -> Client:
        if self._client is None:
            if not config.supabase_url or not config.supabase_key:
                logger.warning("Supabase not configured — using in-memory fallback")
                # We'll handle this gracefully at the API level
                raise RuntimeError("Supabase not configured")
            self._client = create_client(config.supabase_url, config.supabase_key)
        return self._client

    # ─── Traces ───────────────────────────────────────────────────────────

    def insert_trace(self, trace: TraceEvent) -> None:
        """Insert a single trace event into Supabase."""
        data = trace.model_dump(mode="json")
        self.client.table("traces").insert(data).execute()

    def get_session_traces(self, session_id: UUID) -> List[Dict[str, Any]]:
        """Get all traces for a session, ordered by step_number."""
        result = (
            self.client.table("traces")
            .select("*")
            .eq("session_id", str(session_id))
            .order("step_number", desc=False)
            .execute()
        )
        return result.data if result.data else []

    # ─── Sessions ─────────────────────────────────────────────────────────

    def upsert_session(self, session_id: UUID, data: Dict[str, Any]) -> None:
        """Insert or update a session row."""
        self.client.table("sessions").upsert(
            {"session_id": str(session_id), **data},
            on_conflict="session_id",
        ).execute()

    def get_session(self, session_id: UUID) -> Optional[Dict[str, Any]]:
        """Get a single session by ID."""
        result = (
            self.client.table("sessions")
            .select("*")
            .eq("session_id", str(session_id))
            .limit(1)
            .execute()
        )
        return result.data[0] if result.data else None

    def update_session_status(
        self, session_id: UUID, status: SessionStatus, ended_at: Optional[str] = None
    ) -> None:
        """Update session status and optionally set ended_at."""
        data: Dict[str, Any] = {"status": status.value}
        if ended_at is not None:
            data["ended_at"] = ended_at
        self.client.table("sessions").update(data).eq("session_id", str(session_id)).execute()

    def get_active_session_ids(self) -> List[str]:
        """Get IDs of all currently active sessions."""
        result = (
            self.client.table("sessions")
            .select("session_id")
            .eq("status", "active")
            .execute()
        )
        return [row["session_id"] for row in (result.data or [])]

    # ─── Incidents ────────────────────────────────────────────────────────

    def insert_incident(self, incident: IncidentCreate) -> None:
        """Insert a new incident."""
        data = incident.model_dump(mode="json")
        data["incident_id"] = str(incident.incident_id)
        data["session_id"] = str(incident.session_id)
        self.client.table("incidents").insert(data).execute()

    def get_incidents(
        self,
        status: Optional[IncidentStatus] = None,
        limit: int = 20,
        offset: int = 0,
    ) -> List[Dict[str, Any]]:
        """Get incidents with optional status filter and pagination."""
        query = self.client.table("incidents").select("*", count="exact")
        if status:
            query = query.eq("status", status.value)
        result = query.order("triggered_at", desc=True).range(offset, offset + limit - 1).execute()
        return result.data if result.data else []

    def get_session_incidents(self, session_id: UUID) -> List[Dict[str, Any]]:
        """Get all incidents for a session."""
        result = (
            self.client.table("incidents")
            .select("*")
            .eq("session_id", str(session_id))
            .order("triggered_at", desc=True)
            .execute()
        )
        return result.data if result.data else []

    def resolve_incident(self, incident_id: UUID) -> None:
        """Mark an incident as resolved."""
        self.client.table("incidents").update(
            {"status": "resolved", "resolved_at": "now()"}
        ).eq("incident_id", str(incident_id)).execute()

    # ─── Metrics ──────────────────────────────────────────────────────────

    def get_metrics(self) -> MetricsResponse:
        """Compute aggregate metrics for the Face dashboard."""
        try:
            # Refresh materialized view
            self.client.rpc("refresh_metrics_summary").execute()
        except Exception:
            logger.warning("Could not refresh materialized view, reading direct")

        # Build metrics from direct queries as fallback
        sessions_result = self.client.table("sessions").select("*").execute()
        incidents_result = self.client.table("incidents").select("*").execute()

        sessions = sessions_result.data or []
        incidents = incidents_result.data or []

        total_sessions = len(sessions)
        total_cost = sum(float(s.get("total_cost_usd", 0)) for s in sessions)
        cost_saved = sum(float(i.get("cost_saved_usd", 0)) for i in incidents)
        active_incidents = len([i for i in incidents if i.get("status") == "active"])
        resolved_incidents = len([i for i in incidents if i.get("status") == "resolved"])
        killed_sessions = len([s for s in sessions if s.get("status") == "killed"])
        warned_sessions = len([s for s in sessions if s.get("status") in ("warned", "downgraded")])

        return MetricsResponse(
            total_sessions=total_sessions,
            total_cost_usd=total_cost,
            cost_saved_usd=cost_saved,
            active_incidents=active_incidents,
            resolved_incidents=resolved_incidents,
            killed_sessions=killed_sessions,
            warned_sessions=warned_sessions,
        )


# Global singleton
db = DatabaseClient()
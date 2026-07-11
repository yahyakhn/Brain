-- Governor Brain — Supabase PostgreSQL Schema
-- Run this in the Supabase SQL editor to create all required tables.

-- Trace events (written by Plumbing SDK, read by Brain & Face)
CREATE TABLE IF NOT EXISTS traces (
    trace_id UUID PRIMARY KEY,
    agent_id TEXT NOT NULL,
    session_id UUID NOT NULL,
    step_number INTEGER NOT NULL,
    timestamp TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    model_used TEXT NOT NULL,
    tokens_in INTEGER DEFAULT 0,
    tokens_out INTEGER DEFAULT 0,
    cost_usd NUMERIC(12, 8) DEFAULT 0,
    tool_calls JSONB DEFAULT '[]'::jsonb,
    is_retry BOOLEAN DEFAULT FALSE,
    parent_step_id UUID,
    created_at TIMESTAMPTZ DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_traces_session ON traces(session_id);
CREATE INDEX IF NOT EXISTS idx_traces_timestamp ON traces(timestamp DESC);

-- Incidents (written by Brain, read by Face)
CREATE TABLE IF NOT EXISTS incidents (
    incident_id UUID PRIMARY KEY,
    session_id UUID NOT NULL,
    rule_name TEXT NOT NULL,
    severity TEXT NOT NULL CHECK (severity IN ('warn', 'downgrade', 'kill')),
    root_cause TEXT NOT NULL,
    reason TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'active' CHECK (status IN ('active', 'resolved')),
    triggered_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    resolved_at TIMESTAMPTZ,
    cost_saved_usd NUMERIC(12, 8) DEFAULT 0
);

CREATE INDEX IF NOT EXISTS idx_incidents_status ON incidents(status);
CREATE INDEX IF NOT EXISTS idx_incidents_session ON incidents(session_id);

-- Sessions (written by Brain, read by Face)
CREATE TABLE IF NOT EXISTS sessions (
    session_id UUID PRIMARY KEY,
    agent_id TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'active'
        CHECK (status IN ('active', 'warned', 'downgraded', 'killed', 'completed')),
    total_cost_usd NUMERIC(12, 8) DEFAULT 0,
    step_count INTEGER DEFAULT 0,
    current_model TEXT,
    started_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    ended_at TIMESTAMPTZ
);

-- Refresh function for materialized view
CREATE OR REPLACE FUNCTION refresh_metrics_summary()
RETURNS void AS $$
BEGIN
    REFRESH MATERIALIZED VIEW CONCURRENTLY IF EXISTS metrics_summary;
END;
$$ LANGUAGE plpgsql;

-- Materialized view for dashboard metrics
CREATE MATERIALIZED VIEW IF NOT EXISTS metrics_summary AS
SELECT
    COUNT(DISTINCT s.session_id) AS total_sessions,
    COALESCE(SUM(s.total_cost_usd), 0) AS total_cost,
    COUNT(*) FILTER (WHERE s.status = 'killed') AS killed_sessions,
    COUNT(*) FILTER (WHERE s.status IN ('warned', 'downgraded')) AS warned_sessions,
    COALESCE(SUM(i.cost_saved_usd), 0) AS total_cost_saved
FROM sessions s
LEFT JOIN incidents i ON s.session_id = i.session_id
WHERE s.started_at > NOW() - INTERVAL '24 hours';
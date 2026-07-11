# Governor — Brain

Autonomous cost governor for agentic AI. The **Brain** watches agent traces in real time, catches runaway loops using a cheap always-on classifier, and auto-remediates (warn → downgrade → kill).

## Architecture

```
Incoming trace → Rules Engine (fast, ~1ms)
                   │
                   ├─ Clear violation → Remediate
                   │
                   └─ Borderline → Judge Model (Gemma on AMD, ~200-500ms)
                                    │
                                    ├─ Anomaly confirmed → Remediate
                                    │
                                    └─ Clean → No action
```

## Quick Start

```bash
# 1. Install dependencies
pip install -r brain/requirements.txt

# 2. Copy and fill in environment
cp brain/.env.example brain/.env

# 3. Run Supabase schema
#    Paste brain/schema.sql into your Supabase SQL editor

# 4. Start the service
cd brain && python -m brain.api
# OR
uvicorn brain.api:app --reload --port 8000
```

## API Endpoints

| Method | Path | Description |
|--------|------|-------------|
| GET | `/health` | Health check |
| POST | `/api/v1/traces` | Ingest a trace from Plumbing SDK |
| POST | `/api/v1/should-continue` | Remediation gate (call before each step) |
| GET | `/api/v1/metrics` | Summary stats for Face dashboard |
| GET | `/api/v1/incidents` | Incident feed (paginated) |
| GET | `/api/v1/sessions/{id}` | Session detail with incidents |
| POST | `/api/v1/sessions/{id}/replay` | Replay a demo scenario |

Swagger docs at `/docs` when running.

## Detection Rules

| Rule | Trigger | Threshold | Action |
|------|---------|-----------|--------|
| **Cost Spike** | Sum(cost) over 60s window | > $0.50/min | Warn → Downgrade |
| **Retry Storm** | Consecutive retries | > 3 | Warn → Downgrade → Kill |
| **Tool Loop** | Same tool, no state change | > 5 calls | Warn → Downgrade |
| **Token Bloat** | Token usage increasing | > 3 steps | Warn |
| **Stall** | No step received | > 120s idle | Kill |

## Judge Model

Two deployment options:

1. **AMD Developer Cloud (primary)** — Gemma 2 2B IT via ROCm/transformers
2. **Fireworks AI API (fallback)** — Same model, no GPU needed

Set `JUDGE_PROVIDER=amd` or `JUDGE_PROVIDER=fireworks` in `.env`.

## Remediation Tiers

| Tier | Action | SDK Behavior |
|------|--------|-------------|
| Warn | Log the alert | Continue, but notify |
| Downgrade | Switch to cheaper model | Use suggested_model for next step |
| Kill | Hard-stop the session | Stop execution immediately |
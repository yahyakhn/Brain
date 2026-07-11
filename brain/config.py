"""Configuration for the Governor Brain service.

All configurable values loaded from environment variables with sensible defaults.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Dict


@dataclass
class RuleThresholds:
    """Configurable thresholds for each detection rule."""
    cost_spike_window_seconds: int = int(os.getenv("RULE_COST_SPIKE_WINDOW", "60"))
    cost_spike_threshold_usd: float = float(os.getenv("RULE_COST_SPIKE_THRESHOLD", "0.50"))
    retry_storm_max_retries: int = int(os.getenv("RULE_RETRY_STORM_MAX", "3"))
    tool_loop_max_calls: int = int(os.getenv("RULE_TOOL_LOOP_MAX", "5"))
    token_bloat_min_steps: int = int(os.getenv("RULE_TOKEN_BLOAT_STEPS", "3"))
    stall_timeout_seconds: int = int(os.getenv("RULE_STALL_TIMEOUT", "120"))

    @property
    def as_dict(self) -> Dict[str, object]:
        return {
            "cost_spike_window_seconds": self.cost_spike_window_seconds,
            "cost_spike_threshold_usd": self.cost_spike_threshold_usd,
            "retry_storm_max_retries": self.retry_storm_max_retries,
            "tool_loop_max_calls": self.tool_loop_max_calls,
            "token_bloat_min_steps": self.token_bloat_min_steps,
            "stall_timeout_seconds": self.stall_timeout_seconds,
        }


@dataclass
class JudgeConfig:
    """Configuration for the Gemma judge model."""
    enabled: bool = os.getenv("JUDGE_ENABLED", "true").lower() == "true"
    provider: str = os.getenv("JUDGE_PROVIDER", "fireworks")  # "amd" or "fireworks"
    window_size: int = int(os.getenv("JUDGE_WINDOW_SIZE", "10"))
    rate_limit_steps: int = int(os.getenv("JUDGE_RATE_LIMIT", "3"))

    # AMD Developer Cloud
    amd_endpoint: str = os.getenv("AMD_ENDPOINT", "")
    amd_api_key: str = os.getenv("AMD_API_KEY", "")
    amd_model: str = os.getenv("AMD_MODEL", "gemma-2-2b-it")

    # Fireworks AI fallback
    fireworks_api_key: str = os.getenv("FIREWORKS_API_KEY", "")
    fireworks_model: str = os.getenv("FIREWORKS_MODEL", "accounts/fireworks/models/gemma-2-2b-it")
    fireworks_base_url: str = "https://api.fireworks.ai/inference/v1"


@dataclass
class ModelTier:
    """Model downgrade mapping."""
    expensive: str
    cheap: str


@dataclass
class RemediationConfig:
    """Remediation engine settings."""
    model_downgrade_map: Dict[str, str] = field(default_factory=lambda: {
        "gpt-4o": "gpt-4o-mini",
        "gpt-4": "gpt-4o-mini",
        "gpt-4-turbo": "gpt-4o-mini",
        "claude-3-opus": "claude-3-haiku",
        "claude-3-sonnet": "claude-3-haiku",
        "claude-3.5-sonnet": "claude-3-haiku",
        "gemini-1.5-pro": "gemini-1.5-flash",
        "gemini-ultra": "gemini-1.5-flash",
        "llama-3-70b": "llama-3-8b",
        "llama-3.1-70b": "llama-3.1-8b",
        "default": "gpt-4o-mini",
    })
    max_warnings_before_downgrade: int = int(os.getenv("REMEDIATION_MAX_WARNINGS", "2"))


@dataclass
class AppConfig:
    """Top-level application configuration."""
    supabase_url: str = os.getenv("SUPABASE_URL", "")
    supabase_key: str = os.getenv("SUPABASE_SERVICE_KEY", "")
    host: str = os.getenv("BRAIN_HOST", "0.0.0.0")
    port: int = int(os.getenv("BRAIN_PORT", "8000"))
    log_level: str = os.getenv("BRAIN_LOG_LEVEL", "info")
    cors_origins: str = os.getenv("BRAIN_CORS_ORIGINS", "*")

    rules: RuleThresholds = field(default_factory=RuleThresholds)
    judge: JudgeConfig = field(default_factory=JudgeConfig)
    remediation: RemediationConfig = field(default_factory=RemediationConfig)


# Global singleton
config = AppConfig()
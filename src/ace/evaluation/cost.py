"""Operational Cost Estimation Protocol (Appendix D.3, Equation 8).

Cost = (Total Inference Time (hrs) / 1M Claims) * Hourly Rate
Standard cloud rate assumed in the paper: $3.00/hr for an on-demand NVIDIA H100.
"""

from __future__ import annotations

DEFAULT_H100_HOURLY_RATE_USD: float = 3.00
DEFAULT_SCALE_CLAIMS: int = 1_000_000


def estimate_cost_per_million(
    mean_latency_sec: float,
    hourly_rate_usd: float = DEFAULT_H100_HOURLY_RATE_USD,
    scale_claims: int = DEFAULT_SCALE_CLAIMS,
) -> float:
    """Compute operational inference cost per 1M claims via Eq. (8)."""
    if mean_latency_sec < 0:
        raise ValueError("mean_latency_sec must be non-negative.")
    total_hours = (float(mean_latency_sec) * float(scale_claims)) / 3600.0
    return total_hours * float(hourly_rate_usd)


def estimate_hybrid_cost(
    gatekeeper_latency_sec: float,
    llm_latency_sec: float,
    escalation_rate: float,
    hourly_rate_usd: float = DEFAULT_H100_HOURLY_RATE_USD,
    scale_claims: int = DEFAULT_SCALE_CLAIMS,
) -> float:
    """Compute expected hybrid cost given Stage 1 latency, Stage 2 latency, and gamma."""
    effective_latency = float(gatekeeper_latency_sec) + float(escalation_rate) * float(
        llm_latency_sec
    )
    return estimate_cost_per_million(
        effective_latency, hourly_rate_usd=hourly_rate_usd, scale_claims=scale_claims
    )

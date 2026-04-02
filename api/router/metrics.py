"""
Surge-Agent V3 — app/api/router/metrics.py
Live metrics endpoint for the hackathon leaderboard.

Add to main.py:
    from app.api.router.metrics import router as metrics_router
    app.include_router(metrics_router, prefix="/api/v1")
"""
import time
import logging
from fastapi import APIRouter

logger = logging.getLogger(__name__)
router = APIRouter()

# Shared state — updated by analyze_router after each decision
_state = {
    "total_trades":         0,
    "cumulative_pnl_pct":   0.0,
    "wins":                 0,
    "losses":               0,
    "current_drawdown_pct": 0.0,
    "max_drawdown_pct":     0.0,
    "sharpe_ratio":         0.0,
    "artifacts_posted":     0,
    "total_score":          0,
    "circuit_breaker_open": False,
    "last_regime":          "UNKNOWN",
    "last_action":          "HOLD",
    "last_confidence":      0.0,
    "peak_value":           1.0,
    "started_at":           int(time.time()),
}


def record_trade(pnl_pct: float, action: str, confidence: float,
                 regime: str, validation_score: int = 0):
    """Call this from the analyze router after each completed trade."""
    s = _state
    s["total_trades"]       += 1
    s["cumulative_pnl_pct"] += pnl_pct
    s["last_action"]         = action
    s["last_confidence"]     = confidence
    s["last_regime"]         = regime
    if pnl_pct > 0:
        s["wins"]  += 1
    elif pnl_pct < 0:
        s["losses"] += 1

    current_value = 1.0 + s["cumulative_pnl_pct"]
    if current_value > s["peak_value"]:
        s["peak_value"] = current_value
    dd = max(0.0, (s["peak_value"] - current_value) / s["peak_value"])
    s["current_drawdown_pct"] = dd
    if dd > s["max_drawdown_pct"]:
        s["max_drawdown_pct"] = dd
    s["circuit_breaker_open"] = dd >= 0.08

    if validation_score > 0:
        s["artifacts_posted"] += 1
        s["total_score"]      += validation_score


@router.get("/metrics")
async def get_metrics():
    """Live leaderboard metrics. Judges track: Sharpe, PnL, drawdown, validation score."""
    s = _state
    total    = s["total_trades"]
    win_rate = s["wins"] / total if total > 0 else 0.0
    avg_score = s["total_score"] / s["artifacts_posted"] if s["artifacts_posted"] > 0 else 0.0

    return {
        "agent":                  "SurgeAgent-V3",
        "version":                "3.0.0",
        "timestamp":              int(time.time()),
        "status":                 "HALTED" if s["circuit_breaker_open"] else "ACTIVE",
        "total_trades":           total,
        "cumulative_pnl_pct":     round(s["cumulative_pnl_pct"], 6),
        "sharpe_ratio":           round(s["sharpe_ratio"], 4),
        "current_drawdown_pct":   round(s["current_drawdown_pct"], 4),
        "max_drawdown_pct":       round(s["max_drawdown_pct"], 4),
        "win_rate":               round(win_rate, 4),
        "artifacts_posted":       s["artifacts_posted"],
        "avg_validation_score":   round(avg_score, 2),
        "last_regime":            s["last_regime"],
        "last_action":            s["last_action"],
        "last_confidence":        round(s["last_confidence"], 4),
        "circuit_breaker_open":   s["circuit_breaker_open"],
        "uptime_seconds":         int(time.time()) - s["started_at"],
    }


@router.get("/agent/metadata")
async def agent_metadata():
    """ERC-8004 Agent Registration JSON — point setAgentURI() at this endpoint."""
    return {
        "name":           "SurgeAgent-V3",
        "version":        "3.0.0",
        "description":    "Autonomous ETH/USDC trading agent with 5-agent LLM council and full ERC-8004 trust layer",
        "capabilities":   [
            "TRADE_ETH_USDC", "RISK_MANAGED", "MULTI_AGENT_LLM_COUNCIL",
            "MARKET_REGIME_DETECTION", "DYNAMIC_TP_SL", "EIP712_SIGNED_INTENTS",
            "EIP1271_CONTRACT_WALLET", "VALIDATION_ARTIFACTS",
            "STRATEGY_CHECKPOINTS", "CIRCUIT_BREAKER",
        ],
        "ai_architecture": {
            "agents":           ["TechnicalAlpha", "MacroSentiment", "OnChainIntel", "RiskAuditor", "DevilsAdvocate"],
            "regime_detector":  "6-class rule-based (BULL/BEAR/RANGING/ACCUMULATION/DISTRIBUTION/CRISIS)",
            "judge":            "ATR-based TP/SL synthesizer with per-agent weighting",
            "rag":              "ChromaDB per-regime episodic memory",
        },
        "risk_controls": {
            "max_drawdown_pct": "8%",
            "circuit_breaker":  True,
            "min_confidence":   0.60,
            "min_reward_risk":  "1.5:1",
        },
        "trust_standards":  ["ERC-8004", "EIP-712", "EIP-1271", "EIP-155"],
        "endpoints": {
            "analyze":  "/api/v1/analyze",
            "feedback": "/api/v1/trade/feedback",
            "metrics":  "/api/v1/metrics",
            "metadata": "/api/v1/agent/metadata",
        },
        "timestamp": int(time.time()),
    }


@router.get("/health")
async def health():
    return {"status": "UP", "agent": "SurgeAgent-V3", "version": "3.0.0", "timestamp": int(time.time())}
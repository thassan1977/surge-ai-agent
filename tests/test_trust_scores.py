"""Run from the folder that contains `app`:  python -m pytest app/tests"""
import asyncio
import hashlib

import pytest
from chromadb.api.client import SharedSystemClient
from chromadb.utils.embedding_functions import ONNXMiniLM_L6_V2

from app.schemas.market_data import AnalysisRequest, TradeDecision, TradeFeedbackRequest
from app.services.ai_strategist import AIStrategist
from app.services.risk_engine import RiskEngine

REGIME = "BULL_TREND"


def _fake_embedding(self, input):
    """Offline stand-in, so tests do not download ChromaDB's embedding model."""
    return [[b / 255 for b in hashlib.sha256(t.encode()).digest()] for t in input]


@pytest.fixture
def new_strategist(tmp_path, monkeypatch):
    monkeypatch.setattr(ONNXMiniLM_L6_V2, "__call__", _fake_embedding)
    monkeypatch.chdir(tmp_path)  # trade_memory/ is created in the working folder

    def create():
        SharedSystemClient.clear_system_cache()  # reopen from disk, like a real restart
        return AIStrategist()

    return create


def _open_trade(strategist, action):
    strategist.trade_history.add(
        ids=["t1"], documents=["Regime:BULL_TREND RSI:55"],
        metadatas=[{"action": action, "status": "OPEN"}],
    )


def _close_trade(strategist, pnl):
    feedback = TradeFeedbackRequest(
        trade_id="t1", pnl=pnl, exit_reason="TP" if pnl > 0 else "SL", marketRegime=REGIME,
        agentVerdicts=[
            {"agentName": "TechnicalAlpha", "signal": "BUY"},
            {"agentName": "DevilsAdvocate", "signal": "SELL"},
            {"agentName": "MacroSentiment", "signal": "HOLD"},
        ],
    )
    return asyncio.run(strategist.update_trade_memory(feedback))


@pytest.mark.parametrize("action, pnl, right, wrong", [
    ("BUY", 0.02, "TechnicalAlpha", "DevilsAdvocate"),
    ("BUY", -0.02, "DevilsAdvocate", "TechnicalAlpha"),
    ("SELL", 0.02, "DevilsAdvocate", "TechnicalAlpha"),
])
def test_trust_moves_toward_agents_that_were_right(new_strategist, action, pnl, right, wrong):
    strategist = new_strategist()
    _open_trade(strategist, action)

    assert _close_trade(strategist, pnl) is True

    weights = strategist.perf_tracker.get_weights(REGIME)
    assert weights[right] > 0.5 > weights[wrong]
    assert weights["MacroSentiment"] == 0.5  # HOLD is neither rewarded nor penalised


def test_trust_scores_survive_a_restart(new_strategist):
    first = new_strategist()
    _open_trade(first, "BUY")
    _close_trade(first, 0.02)

    assert new_strategist().perf_tracker.get_weights(REGIME) == first.perf_tracker.get_weights(REGIME)
    assert first.perf_tracker.get_weights(REGIME)["TechnicalAlpha"] > 0.5


ALL_BUY = [{"agentName": name, "signal": "BUY"} for name in (
    "TechnicalAlpha", "MacroSentiment", "OnChainIntel",
    "RiskAuditor", "DevilsAdvocate", "MicrostructureAlpha",
)]


@pytest.mark.parametrize("losses, blocked", [(1, False), (19, False), (20, True)])
def test_low_trust_blocks_trades_only_after_enough_results(new_strategist, losses, blocked):
    tracker = new_strategist().perf_tracker
    for _ in range(losses):
        tracker.record_outcome(ALL_BUY, trade_action="BUY", actual_profitable=False, regime=REGIME)

    tracker = new_strategist().perf_tracker  # the count must survive a restart
    assert tracker.get_result_count(REGIME) == losses
    assert tracker.get_result_count("RANGING") == 0
    assert tracker.get_council_confidence(REGIME) < 0.45

    request = AnalysisRequest(news="", balanceUsdc=10_000, market={
        "symbol": "ETH/USDC", "currentPrice": 2200, "rsi": 55, "atr": 9, "ema200": 2150,
        "volatility": 1.2, "marketRegime": REGIME,
    })
    trade = TradeDecision(action="BUY", confidence=0.8, reasoning="test",
                          takeProfitPct=0.014, stopLossPct=0.006, marketRegime=REGIME)
    result = RiskEngine().validate_intent(
        request.market, trade, request,
        tracker.get_council_confidence(REGIME), tracker.get_result_count(REGIME),
    )

    assert result.action == ("HOLD" if blocked else "BUY")
    assert ("COUNCIL_VETO" in result.reasoning) is blocked

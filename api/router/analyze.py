"""
Surge-Agent V3 — app/api/router/analyze.py
"""
import logging
from fastapi import APIRouter, HTTPException
from fastapi.responses import JSONResponse
import os


from app.schemas.market_data import AnalysisRequest, TradeDecision, TradeFeedbackRequest
from app.services.ai_strategist import AIStrategist
from app.services.risk_engine import RiskEngine

logger = logging.getLogger(__name__)

router = APIRouter()

# Singletons — instantiated once when the module loads
ai_strategist = AIStrategist()
risk_engine   = RiskEngine()

TEST_MODE = os.environ.get("SURGE_TEST_MODE", "").upper().strip()


# ─────────────────────────────────────────────────────────────────────────────
# POST /api/v1/analyze
# ─────────────────────────────────────────────────────────────────────────────
@router.post("/analyze")
async def analyze_market(request: AnalysisRequest):
    """
    Main analysis endpoint. Java calls this with MarketState + news context.
 
    CRITICAL: returns JSONResponse with by_alias=True so Java receives camelCase
    field names that match @JsonProperty annotations in AITradeDecision.java:
      marketRegime  (not market_regime)
      tradeId       (not trade_id)
      takeProfitPct (not take_profit_pct)
      stopLossPct   (not stop_loss_pct)
      agentVerdicts (not agent_verdicts)
      regimeConfidence (not regime_confidence)
 
    use by_alias=True
    """
    logger.info("Analyzing %s @ $%.2f", request.market.symbol, request.market.current_price)
 
    try:
        decision = await ai_strategist.get_decision(request)
        if not TEST_MODE:
            decision = risk_engine.validate_intent(request.market, decision, request)
        
        # if (request.market.news_panic_detected
        #         and decision.action == "BUY"
        #         and decision.riskLevel != "CRITICAL"):
        #     decision.reasoning += " (Contrarian buy into panic — high risk.)"
 
        # by_alias=True: serialises market_regime → marketRegime, trade_id → tradeId, etc.
        return JSONResponse(content=decision.model_dump(by_alias=True))

    except Exception as e:
        logger.exception("Analysis failed: %s", e)
        print(f"Analysis error: {e}")
        raise HTTPException(status_code=500, detail=f"Analysis error: {e}")


# ─────────────────────────────────────────────────────────────────────────────
# POST /api/v1/trade/feedback
# ─────────────────────────────────────────────────────────────────────────────

@router.post("/trade/feedback")
async def record_trade_feedback(feedback: TradeFeedbackRequest):
    """
    Called by Java when a trade closes (TP hit, SL hit, or manual revert).

    V2 BUG FIXED: the old router called `ai_strategist.update_trade_memory(feedback)`
    but `feedback` was never defined in the function scope — it used query params
    (trade_id, pnl, exit_reason) but passed an undefined variable.

    V3: accepts a proper TradeFeedbackRequest body. Java should POST JSON:
      {
        "trade_id":      "trade_1234567890.0",
        "pnl":           0.025,
        "exit_reason":   "TP",
        "agentVerdicts": [...],    // optional — enables per-agent attribution
        "marketRegime":  "BULL_TREND"
      }
    """
    logger.info(
        "Trade feedback received: id=%s pnl=%.2f%% exit=%s regime=%s",
        feedback.trade_id, feedback.pnl * 100, feedback.exit_reason, feedback.market_regime,
    )

    success = await ai_strategist.update_trade_memory(feedback)

    return {
        "status":   "learned" if success else "error",
        "trade_id": feedback.trade_id,
        "pnl":      feedback.pnl,
    }


# ─────────────────────────────────────────────────────────────────────────────
# GET /api/v1/health
# ─────────────────────────────────────────────────────────────────────────────

@router.get("/health")
async def health():
    return {"status": "UP", "service": "SurgeAgent-V3-Brain"}
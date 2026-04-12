import logging
from app.schemas.market_data import MarketState, TradeDecision, MarketRegime

logger = logging.getLogger(__name__)

class PositionSizer:
    # ── FIXED: Added missing constants to resolve AttributeError ──────────
    ATR_SL_MULTIPLIER = 2.0        # Multiplier for ATR-based stop loss calculation
    BASE_RISK_PCT = 0.005          # 0.5% base risk
    MAX_RISK_CAP = 0.01            # Never exceed 1% per trade
    MIN_RISK_FLOOR = 0.001         # Never drop below 0.1%
    MIN_STOP_PCT = 0.002           # 0.2% minimum stop loss distance
    MIN_TP_PCT = 0.003             # 0.3% minimum take profit
    MAX_POSITION_PCT = 0.05        # 5% of balance max (Safe for high-leverage/volatile pairs)

    def size(self, balance: float, decision: TradeDecision, state: MarketState,
             bayesian_mean: float = 0.5) -> float:
        """
        Calculates the position size in USDC based on account risk and market volatility.
        """
        if decision.action not in ("BUY", "SELL"):
            return 0.0

        # 1. Base Risk Initialization
        risk = self.BASE_RISK_PCT

        # 2. ELITE: Non-linear Bayesian Performance Multiplier
        # Rewards the agent for historical accuracy (e.g., if mean > 0.5)
        performance_multiplier = (bayesian_mean / 0.5) ** 2
        risk *= performance_multiplier

        # 3. Regime-aware scaling
        # Aggressive in Bull/Accumulation, defensive in Crisis/Distribution
        if state.market_regime in (MarketRegime.CRISIS, MarketRegime.DISTRIBUTION):
            risk *= 0.3
        elif state.market_regime in (MarketRegime.BULL_TREND, MarketRegime.ACCUMULATION):
            risk *= 1.2
        # RANGING / BEAR_TREND stays at 1.0 (Neutral)

        # 4. AI Confidence weighting
        # Scales the risk based on how sure the AI Council is about this specific trade
        risk *= decision.confidence

        # 5. Hard caps for safety
        risk = max(self.MIN_RISK_FLOOR, min(risk, self.MAX_RISK_CAP))

        # 6. Kelly-style position calculation using volatility (ATR)
        # We calculate the stop loss (sl) distance as a percentage.
        # We take the larger of: the AI's suggestion, the 0.2% floor, or the 2x ATR distance.
        atr_pct = (state.atr * self.ATR_SL_MULTIPLIER) / state.current_price if state.current_price > 0 else 0.01
        sl = max(decision.stop_loss_pct, self.MIN_STOP_PCT, atr_pct)
        
        if sl <= 0:
            logger.error("PositionSizer: Invalid stop loss percentage calculated (<= 0)")
            return 0.0

        # Calculate how many dollars we are willing to lose, then divide by stop loss %
        risk_dollars = balance * risk
        position = risk_dollars / sl

        # 7. Liquidity / concentration cap
        # Ensures a single trade never occupies more than 5% of the total wallet balance
        max_position_allowed = balance * self.MAX_POSITION_PCT
        final_position = min(position, max_position_allowed)

        logger.info(
            f"PositionSizer → Risk={risk:.4%} | PerfMult={performance_multiplier:.2f} | "
            f"Regime={state.market_regime.value} | ATR_SL_Pct={sl:.4%} | "
            f"FinalPos=${final_position:,.2f}"
        )

        # Rounded to 4 decimals for precision in exchange orders
        return round(float(final_position), 4)
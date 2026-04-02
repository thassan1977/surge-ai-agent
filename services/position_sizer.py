from app.schemas.market_data import TradeDecision, MarketState, MarketRegime
import logging

logger = logging.getLogger(__name__)

class PositionSizer:
    BASE_RISK_PCT = 0.005          # 0.5% base risk
    MAX_RISK_CAP = 0.01            # Never exceed 1% per trade
    MIN_RISK_FLOOR = 0.001         # Never drop below 0.1%
    MIN_STOP_PCT = 0.002
    MIN_TP_PCT   = 0.003
    MAX_POSITION_PCT = 0.05        # 5% of balance max (was 25% — too aggressive)

    def size(self, balance: float, decision: TradeDecision, state: MarketState,
             bayesian_mean: float = 0.5) -> float:
        if decision.action not in ("BUY", "SELL"):
            return 0.0

        # 1. Base Risk
        risk = self.BASE_RISK_PCT

        # 2. ELITE: Non-linear Bayesian Performance Multiplier
        performance_multiplier = (bayesian_mean / 0.5) ** 2
        risk *= performance_multiplier

        # 3. Regime-aware scaling (exactly as requested)
        if state.market_regime in (MarketRegime.CRISIS, MarketRegime.DISTRIBUTION):
            risk *= 0.3
        elif state.market_regime in (MarketRegime.BULL_TREND, MarketRegime.ACCUMULATION):
            risk *= 1.2
        # RANGING/BEAR_TREND = neutral (1.0)

        # 4. AI Confidence weighting
        risk *= decision.confidence

        # 5. Hard caps
        risk = max(self.MIN_RISK_FLOOR, min(risk, self.MAX_RISK_CAP))

        # 6. Kelly-style position calculation using stop distance
        sl = max(decision.stop_loss_pct, self.MIN_STOP_PCT, (state.atr * self.ATR_SL_MULTIPLIER) / state.current_price)
        if sl <= 0:
            return 0.0

        risk_dollars = balance * risk
        position = risk_dollars / sl

        # 7. Liquidity / concentration cap
        max_position_allowed = balance * self.MAX_POSITION_PCT
        final_position = min(position, max_position_allowed)

        logger.info(
            f"PositionSizer → Risk={risk:.4%} PerfMult={performance_multiplier:.2f} "
            f"Bayesian={bayesian_mean:.3f} Regime={state.market_regime.value} "
            f"Pos=${final_position:,.2f}"
        )

        return round(final_position, 4)
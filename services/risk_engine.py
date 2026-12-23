"""
Surge-Agent V4 — RiskEngine (Elite Institutional Grade)
Update: Deterministic Diagnostic Reasoning (Non-LLM)
"""

from app.schemas.market_data import MarketState, TradeDecision, AnalysisRequest, MarketRegime


class RiskEngine:

    # ── constants (institutional grade) ─────────────────────────────────
    MAX_RSI_FOR_BUY       = 85.0
    MIN_RSI_FOR_SELL      = 15.0
    MAX_VOLATILITY        = 4.5
    MIN_LIQUIDITY_IMBALANCE = -0.8
    MAX_DRAWDOWN_PCT      = 0.20 # was 0.08
    MAX_OPEN_POSITIONS    = 25
    MIN_CONFIDENCE        = 0.60
    MIN_REWARD_RISK       = 1.5
    MAX_CONCURRENT_RISK   = 0.1 # was 0.04
    FUNDING_SQUEEZE_THRESHOLD = -0.0005
    # Closed trades needed in a regime before low agent trust can block trading
    MIN_RESULTS_FOR_TRUST_VETO = 20
    ATR_SL_MULTIPLIER     = 2.0 

    def validate_intent(
        self,
        state: MarketState,
        decision: TradeDecision,
        req: AnalysisRequest = None,
        bayesian_mean: float = 0.5,
        result_count: int = 0,
    ) -> TradeDecision:
        
        if decision.action == "HOLD":
            return decision

        # ── 1. Bayesian Council Confidence Gate ─────────────────────
        if (result_count >= self.MIN_RESULTS_FOR_TRUST_VETO
                and bayesian_mean < 0.45 and decision.action in ("BUY", "SELL")):
            delta = 0.45 - bayesian_mean
            return self._abort(
                decision,
                f"[COUNCIL_VETO] Bayesian win-rate {bayesian_mean:.1%} is {delta:.1%} below the 45% institutional floor. Decision rejected due to low historical probability."
            )

        # ── 2. Funding Squeeze Protection ───────────────────────────
        velocity = getattr(state, 'funding_velocity', 0.0)
        if velocity < self.FUNDING_SQUEEZE_THRESHOLD and decision.action == "SELL":
            return self._abort(
                decision,
                f"[SQUEEZE_ALERTS] Funding velocity ({velocity:.6f}) has breached the {self.FUNDING_SQUEEZE_THRESHOLD} safety floor. Shorts are at high risk of a price-spike liquidation."
            )

        # ── 3. ATR-Safe Targets ───────────────────
        noise_floor = (state.atr * self.ATR_SL_MULTIPLIER) / state.current_price
        if decision.take_profit_pct < noise_floor:
            return self._abort(
                decision,
                f"[STRATEGY_ERROR] TP {decision.take_profit_pct:.4%} is within the market noise floor ({noise_floor:.4%}). Trade is statistically likely to hit SL before reaching TP."
            )

        # ── 4. Portfolio State ────────────────────────────────────
        dd = req.current_drawdown_pct if req else 0.0
        n_pos = req.open_positions_count if req else 0
        total_risk = n_pos * 0.005 

        if dd >= self.MAX_DRAWDOWN_PCT:
            return self._abort(
                decision,
                f"[KILL_SWITCH] Current Drawdown {dd:.1%} has hit the {self.MAX_DRAWDOWN_PCT:.0%} limit. Halting all new exposure to preserve remaining capital.",
                action="CUT_LOSS"
            )

        if total_risk >= self.MAX_CONCURRENT_RISK and decision.action in ("BUY", "SELL"):
            return self._abort(
                decision,
                f"[EXPOSURE_VETO] Concurrent risk {total_risk:.1%} is at the {self.MAX_CONCURRENT_RISK:.1%} cap. No additional margin can be allocated."
            )

        if n_pos >= self.MAX_OPEN_POSITIONS and decision.action == "BUY":
            return self._abort(
                decision,
                f"[CAPACITY_VETO] Active positions ({n_pos}) = Max Allowed ({self.MAX_OPEN_POSITIONS}). Clear existing trades before opening new ones."
            )

        # ── 5. Regime Vetoes ───────────────────────────────
        if state.market_regime == MarketRegime.CRISIS:
            return self._abort(
                decision,
                "[REGIME_VETO] Market is in CRISIS. Volatility relationships are broken. Capital preservation is the 100% priority.",
                action="CUT_LOSS"
            )

        if state.market_regime == MarketRegime.DISTRIBUTION and decision.action == "BUY":
            return self._abort(
                decision,
                f"[REGIME_VETO] Regime is DISTRIBUTION. Smart money flow is Net-Negative. Buying in this zone has a low mathematical alpha."
            )

        # ── 6. News Panic & Volatility ──────────────────────────────────────
        if state.news_panic_detected:
            return self._abort(decision, "[CIRCUIT_BREAKER] High-sentiment panic detected in news aggregate. Halting to avoid slippage/gap risk.")

        if state.volatility > self.MAX_VOLATILITY:
            delta = state.volatility - self.MAX_VOLATILITY
            return self._abort(
                decision,
                f"[VOL_VETO] Realized Volatility ({state.volatility:.2f}) exceeds the {self.MAX_VOLATILITY} cap by {delta:.2f}. Spreads are likely too wide for efficient execution."
            )

        # ── 7. RSI Anti-FOMO ────────────────────────────────────────────────
        if decision.action == "BUY" and state.rsi > self.MAX_RSI_FOR_BUY:
            delta = state.rsi - self.MAX_RSI_FOR_BUY
            return self._abort(
                decision,
                f"[FOMO_VETO] RSI is {state.rsi:.1f} ({delta:.1f} points overbought). Entering here is 'Chasing the Top'."
            )

        if decision.action == "SELL" and state.rsi < self.MIN_RSI_FOR_SELL:
            delta = self.MIN_RSI_FOR_SELL - state.rsi
            return self._abort(
                decision,
                f"[FOMO_VETO] RSI is {state.rsi:.1f} ({delta:.1f} points oversold). Risk of immediate mean-reversion is too high for a short."
            )

        # ── 8. EMA200 Trend Confirmation ────────────────────────────────────
        if (decision.action == "BUY" and state.ema200 > 0 and 
            state.current_price < state.ema200 * 0.98 and decision.confidence < 0.80):
            price_gap = ((state.ema200 - state.current_price) / state.ema200) * 100
            return self._abort(
                decision,
                f"[TREND_VETO] Counter-trend BUY attempt. Price is {price_gap:.1f}% below EMA200. Requires 80% AI confidence (Got {decision.confidence:.2f})."
            )

        # ── 9. Liquidity Check ──────────────────────────────────────────────
        if decision.action == "BUY" and state.order_book_imbalance < self.MIN_LIQUIDITY_IMBALANCE:
            return self._abort(
                decision,
                f"[LIQUIDITY_VETO] Order book imbalance is {state.order_book_imbalance:.3f}. Sell-side pressure outweighs buy-side support. High slippage predicted."
            )

        # ── 10. Minimum Confidence ──────────────────────────────────────────
        if decision.action in ("BUY", "SELL") and decision.confidence < self.MIN_CONFIDENCE:
            return self._abort(
                decision,
                f"[CONFIDENCE_VETO] AI Strategist confidence {decision.confidence:.2f} is below the {self.MIN_CONFIDENCE} institutional requirement."
            )

        # ── 11. Reward:Risk Check ───────────────────────────────────────────
        if decision.stop_loss_pct > 0:
            rr = decision.take_profit_pct / decision.stop_loss_pct
            if rr < self.MIN_REWARD_RISK and decision.action in ("BUY", "SELL"):
                return self._abort(
                    decision,
                    f"[R:R_VETO] Reward/Risk ratio {rr:.2f} < {self.MIN_REWARD_RISK} minimum. Trade does not offer enough profit for the statistical risk."
                )

        # ── 12. Confidence Cap ──────────────────────────────────────────────
        if decision.confidence > 0.98:
            decision.confidence = 0.90
            decision.reasoning += " (System Note: Confidence capped at 0.90 to prevent over-leveraged tail risk.)"

        return decision

    def _abort(self, original: TradeDecision, reason: str, action: str = "HOLD") -> TradeDecision:
        is_exit = action in ("SELL", "CUT_LOSS")
        confidence_value = 1.0 if is_exit else 0.0

        return TradeDecision(
            action=action,
            confidence=confidence_value,
            reasoning=reason,
            riskLevel="CRITICAL",
            take_profit_pct=original.take_profit_pct,
            stop_loss_pct=original.stop_loss_pct,
            market_regime=original.market_regime,
        )
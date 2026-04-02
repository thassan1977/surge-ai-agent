"""
Surge-Agent V4 — app/services/market_regime.py
Classifies the market into 6 regimes using Probabilistic Scoring 
(simulating a Hidden Markov Model).
"""
from app.schemas.market_data import MarketState, MarketRegime

class MarketRegimeDetector:
    def __init__(self):
        self.last_regime = MarketRegime.RANGING  # Hysteresis state (Markov prior)
        self.last_score = 0.65

    def detect(self, state: MarketState) -> MarketRegime:
        # 1. Initialize the probability scorecard for all regimes
        scores = {regime: 0.0 for regime in MarketRegime}

        # Safe attribute fetching for new V4 fields (in case they aren't populated yet)
        vpin = getattr(state, 'vpin', 0.5)

        # ── 2. CRISIS EMISSIONS (Extreme conditions) ──────────────────────────
        if state.volatility > 4.0: scores[MarketRegime.CRISIS] += 0.4
        if 0 < state.fear_greed_index < 15: scores[MarketRegime.CRISIS] += 0.3
        if state.news_panic_detected: scores[MarketRegime.CRISIS] += 0.5
        if state.eth_onchain.gas_price_z_score > 5.0: scores[MarketRegime.CRISIS] += 0.2

        # ── 3. TREND EMISSIONS (Bull vs Bear) ─────────────────────────────────
        if state.ema200 > 0:
            if state.current_price > state.ema200: scores[MarketRegime.BULL_TREND] += 0.3
            if state.current_price < state.ema200: scores[MarketRegime.BEAR_TREND] += 0.3

        if state.distance_to_ema50 > 0.02: scores[MarketRegime.BULL_TREND] += 0.2
        elif state.distance_to_ema50 < -0.02: scores[MarketRegime.BEAR_TREND] += 0.2

        if state.funding_rate > 0.00015: scores[MarketRegime.BULL_TREND] += 0.2
        elif state.funding_rate < -0.00015: scores[MarketRegime.BEAR_TREND] += 0.2

        if state.fear_greed_index > 65: scores[MarketRegime.BULL_TREND] += 0.2
        elif 0 < state.fear_greed_index < 35: scores[MarketRegime.BEAR_TREND] += 0.2

        # ── 4. MICROSTRUCTURE & ON-CHAIN (Smart Money Flow) ───────────────────
        # VPIN (Order flow toxicity) signals institutional selling pressure
        if vpin > 0.7: 
            scores[MarketRegime.DISTRIBUTION] += 0.4
            scores[MarketRegime.BEAR_TREND] += 0.1
        elif vpin < 0.3:
            scores[MarketRegime.ACCUMULATION] += 0.2

        # Exchange flows
        if state.eth_onchain.exchange_net_flow_eth > 3000:
            scores[MarketRegime.DISTRIBUTION] += 0.3
        elif state.eth_onchain.exchange_net_flow_eth < -3000:
            scores[MarketRegime.ACCUMULATION] += 0.3

        # Whale tracking combined with RSI
        if state.eth_onchain.whale_wallet_inflow < -800 and state.rsi > 65:
            scores[MarketRegime.DISTRIBUTION] += 0.3
        if state.eth_onchain.whale_wallet_inflow > 600 and state.rsi < 35:
            scores[MarketRegime.ACCUMULATION] += 0.3

        # ── 5. RANGING EMISSIONS (Mean Reversion setup) ───────────────────────
        if state.volatility < 1.0: scores[MarketRegime.RANGING] += 0.3
        if 40 < state.rsi < 60: scores[MarketRegime.RANGING] += 0.2
        if abs(state.distance_to_ema50) < 0.01: scores[MarketRegime.RANGING] += 0.3
        if -0.00005 < state.funding_rate < 0.00005: scores[MarketRegime.RANGING] += 0.1

        # ── 6. MARKOV HYSTERESIS (Transition Probability) ─────────────────────
        # Markets have "inertia". We add a weight to the current regime so the 
        # model doesn't "flicker" back and forth on minor data changes.
        scores[self.last_regime] += 0.25

        # ── 7. RESOLUTION ─────────────────────────────────────────────────────
        best_regime = max(scores, key=scores.get)

        # Fallback: If the market is completely dead and no score passes a threshold
        if scores[best_regime] < 0.4:
            best_regime = MarketRegime.RANGING

        # Update state memory
        self.last_score = min(scores[best_regime], 1.0) # Cap confidence at 1.0
        self.last_regime = best_regime

        return best_regime

    def get_regime_prompt_context(self, regime: MarketRegime) -> str:
        contexts = {
            MarketRegime.BULL_TREND: (
                "REGIME: BULL_TREND. Price is above EMA200, longs are funded, sentiment is greedy. "
                "Momentum strategies outperform. Be more willing to hold BUY signals longer. "
                "Skepticism of SELL signals is warranted unless RSI is extreme (>85) or on-chain shows distribution."
            ),
            MarketRegime.BEAR_TREND: (
                "REGIME: BEAR_TREND. Price is below EMA200, shorts are funded, sentiment is fearful. "
                "Dead-cat bounces are traps. SELL signals have higher follow-through. "
                "Require very high conviction (>0.80) before recommending BUY. Counter-trend risk is high."
            ),
            MarketRegime.RANGING: (
                "REGIME: RANGING. No strong directional trend. Mean-reversion plays work best. "
                "Buy oversold RSI near support, sell overbought near resistance. "
                "Breakout attempts have ~40% failure rate in ranging markets — treat with scepticism."
            ),
            MarketRegime.ACCUMULATION: (
                "REGIME: ACCUMULATION. Smart money (whales, institutions) is quietly building positions. "
                "ETH leaving exchanges is structurally bullish. Price may still look flat or weak. "
                "Patient BUY signals are valid. Expect breakout within 1-3 sessions."
            ),
            MarketRegime.DISTRIBUTION: (
                "REGIME: DISTRIBUTION. Smart money is offloading into retail buying. "
                "ETH moving TO exchanges signals impending sell pressure. "
                "Strongly bias toward SELL or HOLD. Any BUY signal requires extraordinary conviction."
            ),
            MarketRegime.CRISIS: (
                "REGIME: CRISIS. Extreme fear, panic, or black-swan conditions detected. "
                "Normal TA relationships break down. Liquidity can evaporate instantly. "
                "Default to HOLD unless there is an extreme oversold signal with strong catalyst. "
                "Capital preservation is the ONLY priority right now."
            ),
        }
        return contexts.get(regime, "REGIME: UNKNOWN. Apply maximum caution.")

    def get_regime_confidence(self, state: MarketState, regime: MarketRegime) -> float:
        """
        Returns the calculated probability/score of the current regime.
        """
        # Elite Update: Instead of hardcoded numbers, return the actual HMM score.
        return round(self.last_score, 2)
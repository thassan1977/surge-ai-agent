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
        # ── 1. INITIALISE PROBABILITY SCORECARD (UNCHANGED) ──────────────────
        scores = {regime: 0.0 for regime in MarketRegime}
 
        # Safe attribute fetching for new V4 fields (UNCHANGED)
        vpin = getattr(state, 'vpin', 0.5)
 
        # ─────────────────────────────────────────────────────────────────────
        # 2. CRISIS EMISSIONS — FIXED
        # ─────────────────────────────────────────────────────────────────────
        if state.volatility > 4.0:
            scores[MarketRegime.CRISIS] += 0.4
 
        if state.news_panic_detected:
            scores[MarketRegime.CRISIS] += 0.5
 
        if state.eth_onchain.gas_price_z_score > 5.0:
            scores[MarketRegime.CRISIS] += 0.2
 
        if 0 < state.fear_greed_index < 10 and state.volatility > 3.0:
            scores[MarketRegime.CRISIS] += 0.3 
 
        # ─────────────────────────────────────────────────────────────────────
        # 3. TREND EMISSIONS — UPDATED (FORCE REFRESH)
        # ─────────────────────────────────────────────────────────────────────
        price_trend = getattr(state, 'price_trend', '').upper()
        
        # NEW CHANGE: Fetch raw 1h change to bypass "STABLE" string lag
        change_1h = getattr(state, 'change_1h', 0.0)

        if price_trend == 'DOWN' or change_1h < -0.15:
            scores[MarketRegime.BEAR_TREND] += 0.4
        elif price_trend == 'UP' or change_1h > 0.15:
            # Boost BULL_TREND if we see a micro-move > 0.15% (e.g. +$3 on ETH)
            scores[MarketRegime.BULL_TREND] += 0.4
 
        # EMA200 anchor (UNCHANGED)
        if state.ema200 > 0:
            if state.current_price > state.ema200:
                scores[MarketRegime.BULL_TREND] += 0.3
            if state.current_price < state.ema200:
                scores[MarketRegime.BEAR_TREND] += 0.3
 
        # EMA50 distance (UNCHANGED)
        if state.distance_to_ema50 > 0.02:
            scores[MarketRegime.BULL_TREND] += 0.2
        elif state.distance_to_ema50 < -0.02:
            scores[MarketRegime.BEAR_TREND] += 0.2
 
        # Funding rate (UNCHANGED)
        if state.funding_rate > 0.00015:
            scores[MarketRegime.BULL_TREND] += 0.2
        elif state.funding_rate < -0.00015:
            scores[MarketRegime.BEAR_TREND] += 0.2
 
        # Fear/Greed (UNCHANGED)
        if state.fear_greed_index > 65:
            scores[MarketRegime.BULL_TREND] += 0.2
        elif 0 < state.fear_greed_index < 35:
            scores[MarketRegime.BEAR_TREND] += 0.2
 
        # ─────────────────────────────────────────────────────────────────────
        # 3b. V4 INDICATOR SCORING — UPDATED (FASTER FLIP)
        # ─────────────────────────────────────────────────────────────────────
        ema50_slope  = getattr(state, 'ema50_slope', 0.0)
        ema100_slope = getattr(state, 'ema100_slope', 0.0)
        ema200_slope = getattr(state, 'ema200_slope', 0.0) 
        macd_hist    = getattr(state, 'macd_histogram', 0.0)
        golden_cross = getattr(state, 'golden_cross', False)
        death_cross  = getattr(state, 'death_cross', False)
 
        # NEW CHANGE: Slightly lower slope requirements to catch the start of a bounce
        if ema50_slope > 0.002 and ema100_slope >= 0:
            scores[MarketRegime.BULL_TREND] += 0.20   # Increased weight from 0.15
        elif ema50_slope < -0.002 and ema100_slope <= 0:
            scores[MarketRegime.BEAR_TREND] += 0.20
            
        if ema50_slope > 0.03 and ema100_slope > 0.02 and ema200_slope > 0.01:
            scores[MarketRegime.BULL_TREND] += 0.25
 
        if macd_hist > 0.10:
            scores[MarketRegime.BULL_TREND] += 0.10
        elif macd_hist < -0.10:
            scores[MarketRegime.BEAR_TREND] += 0.10
 
        if golden_cross:
            scores[MarketRegime.BULL_TREND] += 0.20
        if death_cross:
            scores[MarketRegime.BEAR_TREND] += 0.20
 
        # ─────────────────────────────────────────────────────────────────────
        # 4. MICROSTRUCTURE & ON-CHAIN (UNCHANGED)
        # ─────────────────────────────────────────────────────────────────────
        if vpin > 0.7:
            scores[MarketRegime.DISTRIBUTION] += 0.4
            scores[MarketRegime.BEAR_TREND] += 0.1
        elif vpin < 0.3:
            scores[MarketRegime.ACCUMULATION] += 0.2
 
        if state.eth_onchain.exchange_net_flow_eth > 3000:
            scores[MarketRegime.DISTRIBUTION] += 0.3
        elif state.eth_onchain.exchange_net_flow_eth < -3000:
            scores[MarketRegime.ACCUMULATION] += 0.3
 
        if state.eth_onchain.whale_wallet_inflow < -800 and state.rsi > 65:
            scores[MarketRegime.DISTRIBUTION] += 0.3
        if state.eth_onchain.whale_wallet_inflow > 600 and state.rsi < 35:
            scores[MarketRegime.ACCUMULATION] += 0.3
 
        # ─────────────────────────────────────────────────────────────────────
        # 5. RANGING EMISSIONS (UNCHANGED)
        # ─────────────────────────────────────────────────────────────────────
        if state.volatility < 1.0:
            scores[MarketRegime.RANGING] += 0.3
        if 40 < state.rsi < 60:
            scores[MarketRegime.RANGING] += 0.2
        if abs(state.distance_to_ema50) < 0.01:
            scores[MarketRegime.RANGING] += 0.3
        if -0.00005 < state.funding_rate < 0.00005:
            scores[MarketRegime.RANGING] += 0.1
 
        # ─────────────────────────────────────────────────────────────────────
        # 6. MARKOV HYSTERESIS — UPDATED (REDUCED STICKINESS)
        # ─────────────────────────────────────────────────────────────────────
        # NEW CHANGE: Lowered from 0.10 to 0.05 to allow the new price data 
        # to override the previous regime (BEAR_TREND) more easily.
        scores[self.last_regime] += 0.05
 
        # ─────────────────────────────────────────────────────────────────────
        # 7. RESOLUTION (UNCHANGED)
        # ─────────────────────────────────────────────────────────────────────
        best_regime = max(scores, key=scores.get)
        winning_score = scores[best_regime]
 
        if winning_score < 0.4:
            best_regime = MarketRegime.RANGING
            winning_score = 0.45
 
        self.last_score = min(winning_score, 1.0)
        self.last_regime = best_regime
 
        return best_regime


    def get_regime_prompt_context(self, regime: MarketRegime) -> str:
        """
        Returns a one-paragraph context string injected into every agent's
        system prompt so they know what kind of market they're operating in.
        """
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
        if regime == MarketRegime.CRISIS:
            return 0.97
        if regime == MarketRegime.BULL_TREND:
            return min(0.35 + 0.25 * (state.fear_greed_index / 100) + 0.2 * (state.funding_rate > 0), 0.95)
        if regime == MarketRegime.BEAR_TREND:
            return min(0.35 + 0.25 * ((100 - state.fear_greed_index) / 100) + 0.2 * (state.funding_rate < 0), 0.95)
        return 0.68
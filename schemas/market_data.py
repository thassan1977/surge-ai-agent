"""
Surge-Agent V3 — app/schemas/market_data.py  (final)

Changes from previous V3 draft:
  TradeDecision.trade_id        — NEW: Python sets this before returning so Java
                                  can use it as a deterministic cache key instead
                                  of parsing a regex from reasoning text.

  TradeDecision.regime_confidence — NEW: MarketRegimeDetector.get_regime_confidence()
                                  now populates this so the scoring engine can award
                                  the regime bonus point and the artifact snapshot
                                  has a non-zero regimeConfidence.
"""
from pydantic import BaseModel, Field, ConfigDict
from typing import List, Optional, Dict, Any
from pydantic import model_validator
from enum import Enum


# ─────────────────────────────────────────────────────────────────────────────
# Enums
# ─────────────────────────────────────────────────────────────────────────────

class MarketRegime(str, Enum):
    BULL_TREND   = "BULL_TREND"
    BEAR_TREND   = "BEAR_TREND"
    RANGING      = "RANGING"
    ACCUMULATION = "ACCUMULATION"
    DISTRIBUTION = "DISTRIBUTION"
    CRISIS       = "CRISIS"
    UNKNOWN      = "UNKNOWN"

# ─────────────────────────────────────────────────────────────────────────────
# Nested Models
# ─────────────────────────────────────────────────────────────────────────────

class NewsArticle(BaseModel):
    title: str
    source: str
    url: str
    positiveVotes: int = 0
    negativeVotes: int = 0
    panicVotes: int = 0
    timestamp: int
    sentiment_score: float = Field(default=0.0, alias="sentimentScore")
    model_config = ConfigDict(populate_by_name=True)


class EthereumOnChainMetrics(BaseModel):
    gas_price_gwei:        float = Field(default=20.0, alias="gasPriceGwei")
    gas_price_z_score:     float = Field(default=0.0,  alias="gasPriceZScore")
    validator_queue_size:  int   = Field(default=0,    alias="validatorQueueSize")
    staking_apy:           float = Field(default=4.0,  alias="stakingApy")
    l2_net_inflow_eth:     float = Field(default=0.0,  alias="l2NetInflowEth")
    defi_tvl_change_24h:   float = Field(default=0.0,  alias="defiTvlChange24h")
    mev_bundle_count_1h:   int   = Field(default=0,    alias="mevBundleCount1h")
    whale_wallet_inflow:   float = Field(default=0.0,  alias="whaleWalletInflow")
    exchange_net_flow_eth: float = Field(default=0.0,  alias="exchangeNetFlowEth")
    model_config = ConfigDict(populate_by_name=True)


class MarketState(BaseModel):
    symbol: str
   # ── Price & History ───────────────────────────────────────────────────────
    current_price:           float       = Field(alias="currentPrice")
    price_history:           List[float] = Field(default_factory=list, alias="priceHistory")
    change_1h:               float       = Field(default=0.0, alias="change1h")
    change_24h:              float       = Field(default=0.0, alias="change24h")
    price_trend:             str         = Field(default="STABLE", alias="priceTrend")
 
    # ── Order Flow ────────────────────────────────────────────────────────────
    order_book_imbalance:    float = Field(default=0.0, alias="orderBookImbalance")
    volume_delta:            float = Field(default=0.0, alias="volumeDelta")
    cumulative_delta:        float = Field(default=0.0, alias="cumulativeDelta")
    order_flow_imbalance:    float = Field(default=0.0, alias="orderFlowImbalance")
 
    # ── Level 2 Order Book ────────────────────────────────────────────────────
    bids:                    List[List[float]] = Field(default_factory=list)
    asks:                    List[List[float]] = Field(default_factory=list)
    vwap:                    float = Field(default=0.0)
    bid_ask_spread_dollars:  float = Field(default=0.0, alias="bidAskSpreadDollars")
 
    # ── Technicals — RSI ─────────────────────────────────────────────────────
    rsi:                     float = Field(default=50.0)
    rsi_divergence:          bool  = Field(default=False, alias="rsiDivergence")
 
    # ── Technicals — EMAs ────────────────────────────────────────────────────
    ema50:                   float = Field(default=0.0)
    ema100:                  float = Field(default=0.0)
    ema200:                  float = Field(default=0.0)
    distance_to_ema50:       float = Field(default=0.0, alias="distanceToEma50")
    distance_to_ema100:      float = Field(default=0.0, alias="distanceToEma100")
    distance_to_ema200:      float = Field(default=0.0, alias="distanceToEma200")
 
    # EMA slopes — % change over 3 bars (positive=rising, negative=falling)
    ema50_slope:             float = Field(default=0.0, alias="ema50Slope")
    ema100_slope:            float = Field(default=0.0, alias="ema100Slope")
    ema200_slope:            float = Field(default=0.0, alias="ema200Slope")
 
    # EMA cross events
    golden_cross:            bool  = Field(default=False, alias="goldenCross")
    death_cross:             bool  = Field(default=False, alias="deathCross")
 
    # ── Technicals — MACD(12,26,9) ────────────────────────────────────────────
    macd:                    float = Field(default=0.0)
    macd_signal:             float = Field(default=0.0, alias="macdSignal")
    macd_histogram:          float = Field(default=0.0, alias="macdHistogram")
    macd_bullish_cross:      bool  = Field(default=False, alias="macdBullishCross")
    macd_bearish_cross:      bool  = Field(default=False, alias="macdBearishCross")
 
    # ── Technicals — Bollinger Bands(20, 2σ) ──────────────────────────────────
    bb_upper:                float = Field(default=0.0, alias="bbUpper")
    bb_lower:                float = Field(default=0.0, alias="bbLower")
    bb_width:                float = Field(default=0.0, alias="bbWidth")
    bb_upper_touch:          bool  = Field(default=False, alias="bbUpperTouch")
    bb_lower_touch:          bool  = Field(default=False, alias="bbLowerTouch")
    bb_squeeze:              bool  = Field(default=False, alias="bbSqueeze")
 
    # ── Volatility ────────────────────────────────────────────────────────────
    atr:                     float = Field(default=0.0)
    volatility:              float = Field(default=0.0)
 
    # ── Derivatives ───────────────────────────────────────────────────────────
    funding_rate:            float = Field(default=0.0, alias="fundingRate")
    funding_rate_available:  bool  = Field(default=False, alias="fundingRateAvailable")
    open_interest:           float = Field(default=0.0, alias="openInterest")
    open_interest_change_1h: float = Field(default=0.0, alias="openInterestChange1h")
 
    # ── Sentiment ────────────────────────────────────────────────────────────
    rolling_sentiment_score: float             = Field(default=0.0,  alias="rollingSentimentScore")
    recent_headlines:        List[NewsArticle] = Field(default_factory=list, alias="recentHeadlines")
    news_panic_detected:     bool              = Field(default=False, alias="newsPanicDetected")
    fear_greed_index:        int               = Field(default=50,    alias="fearGreedIndex")
 
    # ── Data Quality ─────────────────────────────────────────────────────────
    bar_count:               int   = Field(default=0, alias="barCount")
    
    # Volume-weighted Probability of Informed Trading (0 to 1)
    vpin:                    float = Field(default=0.5 , alias="vpin") 
    # Measure of price randomness (Low = Trending, High = Noise)
    market_entropy:          float = Field(default=0.0 , alias="marketEntropy") 
    # Rate of change in funding (detecting squeeze build-up)
    funding_velocity:        float = Field(default=0.0 , alias="fundingVelocity")    
    
    # ── On-Chain ─────────────────────────────────────────────────────────────
    eth_onchain:   Optional[EthereumOnChainMetrics] = Field(default=None, alias="ethOnchain")
    market_regime: MarketRegime = Field(default=MarketRegime.RANGING, alias="marketRegime")

    
 
    model_config = ConfigDict(populate_by_name=True, alias_generator=None)
 
    @model_validator(mode="after")
    def _fill_defaults(self) -> "MarketState":
        # Null on-chain → safe defaults
        if self.eth_onchain is None:
            self.eth_onchain = EthereumOnChainMetrics()
 
        # fear_greed=0 is Java default, not real value
        if self.fear_greed_index == 0:
            self.fear_greed_index = 50
 
        # RSI=100 with near-zero ATR = ta4j warmup artifact
        if self.rsi >= 99.9 and self.atr < 0.1:
            self.rsi = 50.0
 
        # Clamp RSI to valid range
        self.rsi = max(0.0, min(100.0, self.rsi))
 
        return self
 
    # ── Convenience helpers ───────────────────────────────────────────────────
 
    @property
    def is_ema200_ready(self) -> bool:
        """EMA200 is only reliable after 200 bars (~3.3h at 1-min bars)."""
        return self.ema200 > 0 and self.bar_count >= 200
 
    @property
    def is_macd_ready(self) -> bool:
        return self.bar_count >= 60
 
    @property
    def is_bollinger_ready(self) -> bool:
        return self.bb_upper > 0 and self.bar_count >= 40
 
    @property
    def ema_stack_bullish(self) -> bool:
        """Price > EMA50 > EMA100 > EMA200 — full bull alignment."""
        if self.ema50 <= 0 or self.ema100 <= 0:
            return False
        price_above_50  = self.current_price > self.ema50
        ema50_above_100 = self.ema50 > self.ema100
        ema100_above_200 = (self.ema200 <= 0 or self.ema100 > self.ema200)
        return price_above_50 and ema50_above_100 and ema100_above_200
 
    @property
    def ema_stack_bearish(self) -> bool:
        """Price < EMA50 < EMA100 < EMA200 — full bear alignment."""
        if self.ema50 <= 0 or self.ema100 <= 0:
            return False
        price_below_50  = self.current_price < self.ema50
        ema50_below_100 = self.ema50 < self.ema100
        ema100_below_200 = (self.ema200 <= 0 or self.ema100 < self.ema200)
        return price_below_50 and ema50_below_100 and ema100_below_200
 
class AnalysisRequest(BaseModel):
    market:                MarketState
    news:                  str
    current_drawdown_pct:  float = Field(default=0.0, alias="currentDrawdownPct")
    open_positions_count:  int   = Field(default=0,   alias="openPositionsCount")
    balance_usdc:          float = Field(default=0.0, alias="balanceUsdc")

    model_config = ConfigDict(populate_by_name=True)


class AgentVerdict(BaseModel):
    agent_name:   str
    signal:       str
    conviction:   float
    key_factors:  List[str]
    warnings:     List[str]
    raw_analysis: str


# ─────────────────────────────────────────────────────────────────────────────
# TradeDecision — the response Java deserialises into AITradeDecision.java
# ─────────────────────────────────────────────────────────────────────────────

class TradeDecision(BaseModel):
    # ── V2 fields (unchanged) ────────────────────────────────────────────────
    action:     str   = Field(description="BUY, SELL, HOLD, or CUT_LOSS")
    confidence: float = Field(default=0.0, ge=0, le=1)
    reasoning:  str
    riskLevel:  str   = "HIGH"
    # veto category
    vetoTtriggered:str = Field(default="", alias="vetoTriggered")  # capture exact veto rule
    
    # ── V3: dynamic TP/SL ───────────────────────────────────────────────────
    take_profit_pct: float = Field(default=0.002, alias="takeProfitPct")
    stop_loss_pct:   float = Field(default=0.001, alias="stopLossPct")
    # ── V3: council breakdown ────────────────────────────────────────────────
    agent_verdicts: Optional[List[AgentVerdict]] = Field(default=None, alias="agentVerdicts")
    market_regime:  MarketRegime = Field(default=MarketRegime.RANGING, alias="marketRegime")

    # ── FIX 1: Trade ID ──────────────────────────────────────────────────────
    # Set by AIStrategist._save_to_memory() before returning.
    # Java uses this as the ValidationService artifact cache key.
    # Must use alias "tradeId" to match AITradeDecision @JsonProperty("tradeId").
    trade_id: Optional[str] = Field(default=None, alias="tradeId")

    # ── FIX 2: Regime Confidence ─────────────────────────────────────────────
    # Set by AIStrategist using MarketRegimeDetector.get_regime_confidence().
    # Java ValidationArtifactBuilder populates MarketSnapshot.regimeConfidence
    # from decision.getRegimeConfidence() — was always 0.0 before this fix.
    regime_confidence: float = Field(default=0.65, alias="regimeConfidence")

    model_config = ConfigDict(populate_by_name=True)


class TradeFeedbackRequest(BaseModel):
    trade_id:    str   = Field(..., description="The unique ID generated during get_decision")
    pnl:         float = Field(..., description="Percentage P&L e.g. 0.05 for +5%")
    exit_reason: str   = Field(..., description="SL, TP, or REVERT")
    agent_verdicts: Optional[List[Dict]] = Field(default=None, alias="agentVerdicts")
    market_regime:  str                  = Field(default="RANGING", alias="marketRegime")
    model_config = ConfigDict(populate_by_name=True)
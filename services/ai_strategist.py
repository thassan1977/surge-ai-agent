"""
Surge-Agent V3 — app/services/ai_strategist.py
"""
import os

# ─────────────────────────────────────────────────────────────────────────────
# TEST MODE
# ─────────────────────────────────────────────────────────────────────────────
# Set environment variable to force a BUY decision for integration testing.
# NEVER leave this enabled in production.
#
# Usage:
#   export SURGE_TEST_MODE=BUY        → forces BUY confidence=0.70
#   export SURGE_TEST_MODE=SELL       → forces SELL confidence=0.70
#   export SURGE_TEST_MODE=           → normal operation (default)
#
TEST_MODE = os.environ.get("SURGE_TEST_MODE", "").upper().strip()
from pydantic import ValidationError
import os
from datetime import datetime
from typing import List, Dict
from openai import AsyncOpenAI
import chromadb
import re
import logging
import json
import asyncio
from pydantic import ValidationError

from app.schemas.market_data import (
    AnalysisRequest, MarketState, TradeDecision, AgentVerdict, TradeFeedbackRequest, MarketRegime
)
from app.services.market_regime import MarketRegimeDetector
from app.services.agent_performance import AgentPerformanceTracker
from app.services.order_book_analyzer import OrderBookAnalyzer
from app.services.execution_engine import ExecutionEngine
from app.services.position_sizer import PositionSizer
from app.services.risk_engine import RiskEngine

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Prompt Templates
# ─────────────────────────────────────────────────────────────────────────────
# Models fill instructional angle-bracket placeholders; they copy example strings.
JUDGE_SYSTEM = """\
You are a senior prop-desk trading judge. Synthesize the agent verdicts into ONE final decision.
Output ONLY valid JSON. No other text.

{"action":"HOLD","confidence":0.5,"reasoning":"Synthesis of council verdicts","riskLevel":"MEDIUM","take_profit_pct":0.001,"stop_loss_pct":0.0005,"market_regime":"RANGING"}

MANDATORY VETO RULES (override everything):
- RiskAuditor conviction > 0.72 → MUST HOLD or CUT_LOSS
- CRISIS regime → MUST HOLD or CUT_LOSS
- Drawdown >7.5% → CUT_LOSS
- Liquidity or slippage violation reported → HOLD
- Any BUY/SELL with confidence <0.65 → HOLD
- R:R <1.5 → HOLD

NEW RULE: If exactly one agent has conviction >= 0.75 and all other agents are HOLD with conviction < 0.6, adopt that agent's signal with confidence equal to its conviction.

IF regime == RANGING:
- You MUST pick a direction if any signal exists
- Use 0.55-0.65 confidence for weak edges
- Allow R:R >= 1.2
- HOLD only if signals are completely conflicting
- prefer mean reversion
"""

AGENT_SYSTEM = """\
You are the {agent_name} trading agent. {regime_context}
Output ONLY valid JSON with your ACTUAL analysis of the data provided. No other text.

{{"agent_name":"{agent_name}","signal":"<BUY|SELL|HOLD>","conviction":<0.0-1.0>,"key_factors":["<specific observation from the numbers>","<specific observation from the numbers>"],"warnings":["<specific risk you identified>"],"raw_analysis":"<2-3 sentences referencing the ACTUAL numbers: price, RSI value, OBI value, ATR, etc. DO NOT use generic text.>"}}

MANDATORY: Your raw_analysis MUST reference specific numbers from the data (e.g. 'RSI at 46.9', 'bid wall 22 ETH', 'ATR $0.13'). Generic text is rejected.
signal must be exactly BUY, SELL or HOLD.
"""

# ─────────────────────────────────────────────────────────────────────────────
# Agent prompt builders
# ─────────────────────────────────────────────────────────────────────────────
# New 6th agent prompt
def _build_microstructure_prompt(m) -> str:
    bids_str = "\n".join(f"  {price:.2f} x {qty:.2f}" for price, qty in m.bids[:5])
    asks_str = "\n".join(f"  {price:.2f} x {qty:.2f}" for price, qty in m.asks[:5])

    total_bid_qty = sum(qty for _, qty in m.bids[:10])
    total_ask_qty = sum(qty for _, qty in m.asks[:10])
    imbalance_depth = (total_bid_qty - total_ask_qty) / (total_bid_qty + total_ask_qty) if total_bid_qty + total_ask_qty > 0 else 0

    return f"""
    ETH/USDC MicrostructureAlpha Task:

    ORDER BOOK (top 5 levels):
    Bids:
    {bids_str}
    Asks:
    {asks_str}

    Total volume (top 10 levels): Bids: {total_bid_qty:.2f} ETH, Asks: {total_ask_qty:.2f} ETH
    Imbalance (top 10): {imbalance_depth:.3f} (positive = bid‑heavy)

    Order Flow Imbalance (taker buys - sells): {m.order_flow_imbalance:.2f}
    VWAP: {m.vwap:.2f}
    Current price: {m.current_price:.2f}

    Analyze the order book for hidden liquidity, spoofing, absorption, or iceberg orders.
    Consider the order flow imbalance: large positive flow with balanced book may indicate genuine buying.
    Large negative flow with balanced book may indicate selling pressure.
    If flow is strong in one direction and book imbalance agrees, that is a high‑conviction signal.
    If they diverge (e.g., positive flow but ask‑heavy book), it could be a trap.

    Return JSON only with fields: agent_name, signal (BUY/SELL/HOLD), conviction (0‑1), key_factors (list), warnings (list), raw_analysis (2‑3 sentences).
    """

def _build_technical_prompt(m, past_lessons: list) -> str:
    lessons_str = "\n".join(str(l) for l in past_lessons[:2]) or "No similar history."

    rsi = m.rsi
    rsi_label = (
        "OVERSOLD" if rsi < 30 else
        "BEARISH_LEAN" if rsi < 45 else
        "NEUTRAL" if rsi < 55 else
        "BULLISH_MOMENTUM" if rsi < 68 else
        "APPROACHING_OVERBOUGHT" if rsi < 75 else
        "OVERBOUGHT"
    )

    ob_alert = ""
    if abs(m.order_book_imbalance) > 0.7:
        direction = "BID-HEAVY — buy pressure dominant" if m.order_book_imbalance > 0 \
                    else "ASK-HEAVY — sell pressure dominant"
        ob_alert = f"\n  ⚠ OBI ALERT: {m.order_book_imbalance:+.3f} ({direction})"

    # Level 2 summary
    l2_summary = ""
    if m.bids and m.asks:
        top_bid_qty  = m.bids[0][1] if len(m.bids[0]) > 1 else 0
        top_ask_qty  = m.asks[0][1] if len(m.asks[0]) > 1 else 0
        bid10 = sum(row[1] for row in m.bids[:10] if len(row) > 1)
        ask10 = sum(row[1] for row in m.asks[:10] if len(row) > 1)
        ratio = bid10 / ask10 if ask10 > 0 else 0
        l2_summary = (
            f"\nLEVEL 2 (TOP 3 LEVELS):\n"
            f"  Best Bid: ${m.bids[0][0]:.2f} × {top_bid_qty:.3f} ETH\n"
            f"  Best Ask: ${m.asks[0][0]:.2f} × {top_ask_qty:.3f} ETH\n"
            f"  Bid/Ask Ratio (top 10): {ratio:.1f}:1 "
            f"({'bid wall' if ratio > 5 else 'balanced' if ratio > 0.5 else 'ask wall'})\n"
        )

    vwap_dist = ((m.current_price - m.vwap) / m.vwap * 100) if m.vwap > 0 else 0
    vwap_note = f"{'above' if vwap_dist >= 0 else 'below'} VWAP by {abs(vwap_dist):.4f}%"

    # NEW: Cross Events & Stack Alignments
    cross_events = []
    if m.golden_cross: cross_events.append("GOLDEN CROSS (50 > 100)")
    if m.death_cross: cross_events.append("DEATH CROSS (50 < 100)")
    cross_str = f" | ⚠ {', '.join(cross_events)}" if cross_events else ""
    
    stack_note = " [FULL BULL STACK]" if m.ema_stack_bullish else " [FULL BEAR STACK]" if m.ema_stack_bearish else ""

    # NEW: MACD Block
    macd_text = ""
    if m.is_macd_ready:
        macd_cross = " [BULLISH CROSS]" if m.macd_bullish_cross else " [BEARISH CROSS]" if m.macd_bearish_cross else ""
        macd_text = f"  MACD(12,26,9): Hist {m.macd_histogram:+.4f} | Signal {m.macd_signal:+.4f}{macd_cross}\n"

    # NEW: Bollinger Bands Block
    bb_text = ""
    if m.is_bollinger_ready:
        squeeze_note = " [⚠ VOLATILITY SQUEEZE]" if m.bb_squeeze else ""
        touch_note = " [UPPER BAND TOUCH (Overbought)]" if m.bb_upper_touch else " [LOWER BAND TOUCH (Oversold)]" if m.bb_lower_touch else ""
        bb_text = f"  Bollinger(20,2): Width {m.bb_width:.4f}{squeeze_note}{touch_note}\n"

    header = (
        f"ETH/USDC Technical Analysis Task:\n\n"
        f"PRICE DATA:\n"
        f"  Current: ${m.current_price:,.4f} ({vwap_note})\n"
        f"  VWAP: ${m.vwap:,.4f}\n"
        f"  Trend 1h: {m.price_trend} ({m.change_1h:+.3f}%)\n"
        f"  EMA50: ${m.ema50:,.2f} | Slope: {m.ema50_slope:+.4f}%\n"
        f"  EMA100: ${m.ema100:,.2f} | Distance: {m.distance_to_ema100:+.4f}%{cross_str}\n"
        f"  EMA200: ${m.ema200:,.2f} | Distance: {m.distance_to_ema200:+.4f}%{stack_note}\n\n"
        f"TECHNICALS:\n"
        f"  RSI: {rsi:.1f} [{rsi_label}] | Divergence: {m.rsi_divergence}\n"
        + macd_text
        + bb_text
        + f"  ATR: ${m.atr:.4f} ({m.atr / m.current_price * 100:.4f}% of price)\n"
        f"  Volatility (StdDev): {m.volatility:.4f}\n"
        f"  OBI: {m.order_book_imbalance:+.4f}{ob_alert}\n"
        f"  Order Flow Imbalance: {m.order_flow_imbalance:+.2f} (taker buys − sells)\n"
        f"  Volume Delta: {m.volume_delta:+.2f} | Cumulative: {m.cumulative_delta:+.2f}\n"
        + l2_summary + "\n"
    )
    return (header
            + "HISTORICAL LESSONS (similar RSI/regime setups):\n"
            + lessons_str
            + "\n\nAnalyze using the ACTUAL numbers above. Reference MACD, Bollinger Bands, EMA crosses, and L2 data specifically. Return JSON only.\n")

def _build_macro_prompt(m, news: str) -> str:
    fg = m.fear_greed_index
    if fg <= 20:
        fg_label = "EXTREME_FEAR"
        fg_note  = "  ⚠ EXTREME FEAR: historically the strongest contrarian BUY zone. Low = depressed selling, not weakness."
    elif fg <= 40:
        fg_label = "FEAR"
        fg_note  = "  Bearish sentiment — not yet extreme. Watch for capitulation confirmation."
    elif fg <= 60:
        fg_label = "NEUTRAL"
        fg_note  = ""
    elif fg <= 80:
        fg_label = "GREED"
        fg_note  = "  Elevated greed — new longs carry more risk of crowding."
    else:
        fg_label = "EXTREME_GREED"
        fg_note  = "  ⚠ EXTREME GREED: historically precedes corrections. Reduce BUY conviction."

    fr = m.funding_rate
    fr_note = ""
    if fr < -0.0002:
        fr_note = " [SHORTS PAYING — potential squeeze, bullish lean]"
    elif fr > 0.0002:
        fr_note = " [LONGS PAYING — crowded long side, adds downside risk]"

    headlines = "\n".join(
        f"  - {h.title}" for h in m.recent_headlines[:5]
    ) or "  None"

    return (
        f"ETH/USDC Macro & Sentiment Analysis Task:\n\n"
        f"SENTIMENT:\n"
        f"  Fear/Greed Index: {fg}/100 [{fg_label}]\n"
        + (fg_note + "\n" if fg_note else "")
        + f"  Panic Detected: {m.news_panic_detected}\n"
        f"  Rolling Sentiment Score: {m.rolling_sentiment_score:+.3f} (negative=bearish, positive=bullish)\n"
        f"  Funding Rate: {fr:.6f}{fr_note}\n"
        f"  Open Interest Change 1h: {m.open_interest_change_1h:+.2f}%\n\n"
        f"NEWS:\n"
        f"  AI Summary: {news}\n"
        f"  Top Headlines:\n"
        + headlines
        + "\n\nAnalyze the macro and sentiment picture using the ACTUAL numbers above. "
        f"Reference Fear/Greed={fg} explicitly. Return JSON only.\n"
    )


def _build_onchain_prompt(m) -> str:
    o = m.eth_onchain

    # If all signals at defaults, tell agent explicitly — prevents hallucination
    all_default = all(v == 0.0 for v in [
        o.exchange_net_flow_eth, o.whale_wallet_inflow,
        o.defi_tvl_change_24h, o.gas_price_z_score, o.l2_net_inflow_eth
    ])
    if all_default:
        return (
            "ETH/USDC On-Chain Intelligence Task:\n\n"
            "DATA STATUS: On-chain feed returning default values only — live data unavailable.\n"
            "Do NOT invent signals. Do NOT reference gas prices or exchange flows that are at zero.\n"
            "Return HOLD with conviction=0.3.\n"
            'key_factors must include "on-chain data unavailable".\n'
            "Return JSON only.\n"
        )

    exchange_note = ""
    if o.exchange_net_flow_eth < -5000:
        exchange_note = " ← STRONG BULL: large ETH leaving exchanges = accumulation"
    elif o.exchange_net_flow_eth < -1000:
        exchange_note = " ← mild bullish: ETH leaving exchanges"
    elif o.exchange_net_flow_eth > 5000:
        exchange_note = " ← BEARISH: ETH flowing to exchanges = distribution"
    elif o.exchange_net_flow_eth > 1000:
        exchange_note = " ← mild bearish: ETH moving to exchanges"

    return (
        f"ETH/USDC On-Chain Intelligence Task:\n\n"
        f"ON-CHAIN SIGNALS:\n"
        f"  Gas Price: {o.gas_price_gwei:.1f} gwei (Z-score: {o.gas_price_z_score:+.2f} vs 30d avg)\n"
        f"  Exchange Net Flow: {o.exchange_net_flow_eth:+,.0f} ETH{exchange_note}\n"
        f"  Whale Inflow: {o.whale_wallet_inflow:+,.0f} ETH  [positive=accumulating=bullish]\n"
        f"  DeFi TVL 24h: {o.defi_tvl_change_24h:+.2f}%\n"
        f"  L2 Net Inflow: {o.l2_net_inflow_eth:+,.0f} ETH\n"
        f"  MEV Bundles 1h: {o.mev_bundle_count_1h}\n"
        f"  Validator Queue: {o.validator_queue_size} | Staking APY: {o.staking_apy:.2f}%\n\n"
        f"RULES:\n"
        f"  - Only reference signals that are NON-ZERO\n"
        f"  - If exchange flow and whale inflow are both zero, state this directly\n"
        f"  - Do NOT invent signals from default values\n"
        f"Return JSON only.\n"
    )


def _build_risk_prompt(m, req, past_lessons: list) -> str:
    lessons_str = "\n".join(str(l) for l in past_lessons[:2]) or "No risk history."
    header = (
        f"ETH/USDC Risk Audit Task:\n\n"
        f"RISK SIGNALS:\n"
        f"  Current Price: ${m.current_price:,.2f}\n"
        f"  Volatility: {m.volatility:.4f} | ATR: ${m.atr:.4f} ({m.atr / m.current_price * 100:.4f}%)\n"
        f"  RSI: {m.rsi:.1f}\n"
        f"  News Panic: {m.news_panic_detected}\n"
        f"  Fear/Greed: {m.fear_greed_index}/100\n\n"
        f"PORTFOLIO STATE:\n"
        f"  Current Drawdown: {req.current_drawdown_pct:.1%}\n"
        f"  Open Positions: {req.open_positions_count}\n\n"
    )
    return header + "HISTORICAL RISK LESSONS:\n" + lessons_str + "\n\nAudit the risk. Flag any reasons this trade should NOT be taken.\nReturn JSON only.\n"


def _build_devils_prompt(m, req) -> str:
    rsi = m.rsi
    if rsi < 30:
        rsi_label = "OVERSOLD — bears already exhausted, bounce risk high"
    elif rsi < 45:
        rsi_label = "BEARISH_LEAN — mild bearish momentum, no extreme"
    elif rsi < 55:
        rsi_label = "NEUTRAL — no edge from RSI, do not use as a directional signal"
    elif rsi < 68:
        rsi_label = "BULLISH_MOMENTUM — momentum building, not yet overbought"
    elif rsi < 75:
        rsi_label = "APPROACHING_OVERBOUGHT — caution for new longs"
    else:
        rsi_label = "OVERBOUGHT — legitimate reversal risk"

    fg = m.fear_greed_index
    fg_label = ("EXTREME_FEAR (contrarian BUY zone)" if fg <= 20
                else "FEAR" if fg <= 40
                else "NEUTRAL" if fg <= 60
                else "GREED" if fg <= 80
                else "EXTREME_GREED (contrarian SELL zone)")

    macd_hist = m.macd_histogram if m.is_macd_ready else 0.0
    bb_squeeze = "YES (Breakout imminent, trend may reverse)" if (m.is_bollinger_ready and m.bb_squeeze) else "NO"

    return (
        f"ETH/USDC Devil's Advocate Task:\n\n"
        f"Your ONLY job: argue AGAINST majority consensus with DATA.\n"
        f"If most signals are bullish → find the strongest bear case.\n"
        f"If most signals are bearish → find reasons this is a bottom.\n\n"
        f"MARKET DATA (argue against these):\n"
        f"  Price: ${m.current_price:,.2f} | Trend: {m.price_trend} | Change 1h: {m.change_1h:+.3f}%\n"
        f"  RSI: {rsi:.1f} [{rsi_label}]\n"
        f"  MACD Histogram: {macd_hist:+.4f}\n"
        f"  EMA Stack: Bullish={m.ema_stack_bullish} | Bearish={m.ema_stack_bearish}\n"
        f"  Bollinger Squeeze: {bb_squeeze}\n"
        f"  Fear/Greed: {fg}/100 [{fg_label}]\n"
        f"  OBI: {m.order_book_imbalance:+.3f} | Volume Delta: {m.volume_delta:+.2f}\n"
        f"  ATR: ${m.atr:.4f} | Volatility: {m.volatility:.4f}\n"
        f"  Exchange Flow: {m.eth_onchain.exchange_net_flow_eth:+,.0f} ETH\n"
        f"  Drawdown: {req.current_drawdown_pct:.1%} | Open Positions: {req.open_positions_count}\n\n"
        f"RULES:\n"
        f"  - Base your argument on the ACTUAL numbers above\n"
        f"  - Highlight contradictory indicators (e.g., Bullish EMAs but Bearish MACD)\n"
        f"  - High conviction (>= 0.75) = your bear/bull case is strong enough to VETO a trade\n"
        f"  - If signals are genuinely neutral (RSI ~50, no trend), HOLD with conviction 0.4\n"
        f"Return JSON only.\n"
    )
        # f"  - Do NOT call RSI overbought unless it is actually > 70\n"
        # f"  - Do NOT call RSI oversold unless it is actually < 30\n"




def _build_judge_prompt(verdicts: list, weights: Dict, m, req) -> str:
    verdicts_str = json.dumps(verdicts, indent=2)
    weights_str  = json.dumps(weights, indent=2)

    price = m.current_price
    atr_pct = m.atr / price if price > 0 else 0.0001

    regime_val = m.market_regime.value
    if regime_val == "BULL_TREND":
        tp_suggested = round(atr_pct * 2.5, 6)
        sl_suggested = round(atr_pct * 1.0, 6)
    elif regime_val == "BEAR_TREND":
        tp_suggested = round(atr_pct * 1.2, 6)
        sl_suggested = round(atr_pct * 0.8, 6)
    elif regime_val == "CRISIS":
        tp_suggested = round(atr_pct * 1.0, 6)
        sl_suggested = round(atr_pct * 0.5, 6)
    else:  # RANGING, ACCUMULATION, DISTRIBUTION
        tp_suggested = round(atr_pct * 1.5, 6)
        sl_suggested = round(atr_pct * 1.0, 6)

    prompt = (
        "COUNCIL VERDICTS:\n"
        + verdicts_str
        + "\n\nAGENT WEIGHTS (based on historical accuracy in current regime):\n"
        + weights_str
        + f"""

MARKET CONTEXT:
  Current Price: ${price:,.2f}
  ATR (dollars): ${m.atr:.4f}
  ATR (% of price): {atr_pct * 100:.4f}%
  Regime: {regime_val}
  Portfolio Drawdown: {req.current_drawdown_pct:.1%}
  Open Positions: {req.open_positions_count}

MICROSTRUCTURE:
  Order Flow Imbalance: {m.order_flow_imbalance:.2f}
  VWAP: {m.vwap:.2f}
  Top Book Imbalance: {m.order_book_imbalance:.3f}

RULE: If exactly one agent has conviction >= 0.75 and all other agents are HOLD with conviction < 0.6, 
      adopt that agent's signal with confidence equal to its conviction. Override all other considerations.

TP/SL — USE THESE EXACT DECIMAL VALUES (already converted from ATR to fraction of price):
  Suggested take_profit_pct: {tp_suggested}
  Suggested stop_loss_pct:   {sl_suggested}

These are decimal fractions (0.001 = 0.1%). Do not multiply or divide them further.
In CRISIS regime: action must be HOLD.

Synthesize one decision. Use the suggested TP/SL unless you have strong reason to deviate.
Output JSON only.
"""
    )
    return prompt


# ─────────────────────────────────────────────────────────────────────────────
# Main Strategist
# ─────────────────────────────────────────────────────────────────────────────

class AIStrategist:
    def __init__(self):
        self.client = AsyncOpenAI(base_url="http://localhost:11434/v1", api_key="local")
        self.primary_model   = "llama3:8b"
        self.reasoning_model = "llama3:8b"
        self.fallback_model  = "deepseek-coder:latest"

        self.chroma        = chromadb.PersistentClient(path="./trade_memory")
        self.trade_history = self.chroma.get_or_create_collection("trade_history")
        self.regime_history= self.chroma.get_or_create_collection("regime_history")
        self.llm_archive = self.chroma.get_or_create_collection("llm_archive")  # Phase 5

        self.regime_detector = MarketRegimeDetector()
        self.perf_tracker    = AgentPerformanceTracker(self.chroma)

        self.order_book_analyzer = OrderBookAnalyzer()
        self.execution_engine    = ExecutionEngine()
        self.position_sizer      = PositionSizer()
        self.risk_engine         = RiskEngine()

    # ── NEW: Deterministic Reasoning Factory ────────────────────────────────
    def _build_halt_reason(self, category: str, details: str, math: str, m: MarketState) -> str:
        """Generates professional executive reasoning for trade halts."""
        regime_name = m.market_regime.value if hasattr(m, 'market_regime') else "UNKNOWN"
        return (
            f"### EXECUTION VETO: {category} ###\n"
            f"Context: {details}\n"
            f"Regime: {regime_name} | Logic: {math}\n"
            f"Action: HOLD | Confidence: 0.0% | Status: RISK_AVERSION"
        )

    def _finalize_decision(self, decision: TradeDecision, m: MarketState, req: AnalysisRequest, liq_comp: float) -> TradeDecision:
        """Wraps the decision with a world-class institutional summary."""
        if decision.action == "HOLD" and decision.confidence == 0.0:
            return decision # Already formatted by _build_halt_reason

        balance = getattr(req, "balance_usdc", 100000.0)
        # Pass bayesian_mean if available in your class scope, else default to 0.5
        bayesian_mean = getattr(self, 'last_bayesian_mean', 0.5) 
        final_size = self.position_sizer.size(balance, decision, m, bayesian_mean)
        
        size_pct = (final_size / balance) * 100
        risk_at_stop = (final_size * decision.stop_loss_pct)
        portfolio_risk_pct = (risk_at_stop / balance) * 100
        
        # Professional Enrichment String
        summary = (
            f"\n\n### STRATEGIC SUMMARY ###\n"
            f"Regime: {m.market_regime.value} | Liquidity Health: {liq_comp:.2f}/1.0\n"
            f"Action: {decision.action} ({decision.confidence*100:.1f}% Conviction)\n"
            f"Allocation: {size_pct:.2f}% (${final_size:,.2f}) | "
            f"Risk/Equity: {portfolio_risk_pct:.2f}% at stop-loss."
        )
        
        decision.reasoning += summary
        return decision    
    # ─────────────────────────────────────────────────────────────────────────
    # Public API
    # ─────────────────────────────────────────────────────────────────────────

    async def get_decision(self, req: AnalysisRequest) -> TradeDecision:
        m = req.market

        # ── TEST MODE ─────────────────────────────────────────────────────────
        if TEST_MODE in ("BUY", "SELL"):
            regime = self.regime_detector.detect(m)
            price  = m.current_price
            atr_pct = m.atr / price if price > 0 else 0.001

            tp = round(atr_pct * 2.0, 6)
            sl = round(atr_pct * 1.0, 6)

            trade_id = f"trade_{datetime.now().timestamp()}_TEST"

            decision = TradeDecision(
                action=TEST_MODE,
                confidence=0.70,
                reasoning=f"TEST MODE forced {TEST_MODE}",
                riskLevel="LOW",
                take_profit_pct=tp if tp > 0.0001 else 0.002,
                stop_loss_pct=sl if sl > 0.0001 else 0.001,
                market_regime=regime,
            )

            decision.trade_id = trade_id
            decision.regime_confidence = 0.70
            decision.agent_verdicts = []

            self._save_to_memory(trade_id, m, regime, decision)
            return decision

        # ── ORDER BOOK INTELLIGENCE ───────────────────────────────────────────
        ob_metrics = self.order_book_analyzer.analyze(m)
        execution_plan = self.execution_engine.simulate_execution(m, ob_metrics)

        liquidity_score = float(ob_metrics.get("liquidity_score", 1.0))
        spread = float(ob_metrics.get("spread", 0.001))
        slippage = float(execution_plan.get("expected_slippage", 0.0))
        obi = float(m.order_book_imbalance or 0.0)

        price = m.current_price
        atr_pct = (m.atr / price) if price > 0 else 0.001
        slippage_pct = slippage

        # ── NORMALIZED COMPONENTS ─────────────────────────────────────────────
        slippage_score = max(0.0, 1 - (slippage_pct / (atr_pct + 1e-6)))
        spread_score = max(0.0, 1.0 - (spread / 0.0025))  # 0.0025 = 25 bps threshold
        obi_boost = min(abs(obi), 1.0) * 0.25

        liquidity_composite = (
            0.45 * liquidity_score +
            0.25 * slippage_score +
            0.20 * spread_score +
            0.10 * obi_boost
        )
        liquidity_composite = max(0.0, min(liquidity_composite, 1.0))

        # ── HARD STOP FOR EXTREME LIQUIDITY ───────────────────────────────────
        if liquidity_composite < 0.15:
            return self._hard_hold(self._build_halt_reason(
                "LIQUIDITY_DEPTH",
                "Order book depth insufficient for institutional fills. Predicted market impact exceeds alpha.",
                f"Composite {liquidity_composite:.2f} < 0.15", m
            ))

        # ── ATR / SPREAD VIABILITY GATE (real dollars) ────────────────────────
        spread_dollars = float(ob_metrics.get("spread_dollars", spread * m.current_price))
        atr_dollars = m.atr
        if atr_dollars > 0 and spread_dollars > 0 and atr_dollars < spread_dollars * 3.0:
            return self._hard_hold(self._build_halt_reason(
                "NEGATIVE_EXPECTANCY",
                "Asset volatility compressed relative to spread. Statistical edge is non-executable.",
                f"ATR ${atr_dollars:.4f} < 3× Spread ${spread_dollars:.4f}", m
            ))

        # ── SOFT PENALTY (size reduction) ─────────────────────────────────────
        if liquidity_composite < 0.35:
            liquidity_penalty = 0.6
        elif liquidity_composite < 0.65:
            liquidity_penalty = 0.8
        else:
            liquidity_penalty = 1.0

        # Only block if execution truly impossible
        if not execution_plan["viable"] and liquidity_composite < 0.3:
            # Provide deeper microstructure insight
            depth_detail = ""
            if m.bids and m.asks and len(m.bids) >= 2 and len(m.asks) >= 2:
                bid2 = m.bids[1][0] if len(m.bids[1]) > 0 else m.bids[0][0]
                ask2 = m.asks[1][0] if len(m.asks[1]) > 0 else m.asks[0][0]
                depth_detail = f"Second level spreads: bid {bid2:.2f}, ask {ask2:.2f}. Book is thin."
            else:
                depth_detail = "Order book depth insufficient for size."

            return self._hard_hold(self._build_halt_reason(
                "EXECUTION_VETO",
                f"Market impact would exceed edge. {depth_detail}",
                f"Liquidity composite {liquidity_composite:.2f} < 0.3", m
            ))

        # ── REGIME DETECTION ──────────────────────────────────────────────────
        regime = self.regime_detector.detect(m)
        m.market_regime = regime
        regime_context = self.regime_detector.get_regime_prompt_context(regime)

        # ── PERFORMANCE TRACKING ──────────────────────────────────────────────
        agent_weights = self.perf_tracker.get_weights(regime.value)
        bayesian_mean = self.perf_tracker.get_council_confidence(regime.value)

        # ── MEMORY ────────────────────────────────────────────────────────────
        past_lessons, regime_lessons = await asyncio.gather(
            self._query_trade_memory(m.rsi, m.price_trend, regime.value),
            self._query_regime_memory(regime.value),
        )

        # ── AGENT COUNCIL ─────────────────────────────────────────────────────
        agent_tasks = [
            self._run_agent("TechnicalAlpha", _build_technical_prompt(m, past_lessons), regime_context),
            self._run_agent("MacroSentiment", _build_macro_prompt(m, req.news), regime_context),
            self._run_agent("OnChainIntel", _build_onchain_prompt(m), regime_context),
            self._run_agent("RiskAuditor", _build_risk_prompt(m, req, past_lessons), regime_context),
            self._run_agent("DevilsAdvocate", _build_devils_prompt(m, req), regime_context),
            self._run_agent("MicrostructureAlpha", _build_microstructure_prompt(m), regime_context),
        ]
        raw_results = await asyncio.gather(*agent_tasks, return_exceptions=True)
        verdicts, verdict_dicts = self._parse_all_agents(raw_results)

        # ── CONFLICT DETECTION ────────────────────────────────────────────────
        buy_convictions  = [v.conviction for v in verdicts if v.signal == "BUY"]
        sell_convictions = [v.conviction for v in verdicts if v.signal == "SELL"]
        buy_max = max(buy_convictions) if buy_convictions else 0
        sell_max = max(sell_convictions) if sell_convictions else 0

        if buy_max > 0.65 and sell_max > 0.65:
            return self._hard_hold(self._build_halt_reason(
                "COUNCIL_SCHISM",
                "High-conviction directional conflict between agents.",
                f"BUY max {buy_max:.2f} vs SELL max {sell_max:.2f}", m
            ))

        # ── LONE HIGH-CONVICTION AGENT BYPASS ─────────────────────────────────
        non_hold_agents = [v for v in verdicts if v.signal != "HOLD"]
        if len(non_hold_agents) == 1:
            lone_agent = non_hold_agents[0]
            other_hold_convictions = [v.conviction for v in verdicts if v.signal == "HOLD"]
            if lone_agent.conviction >= 0.75 and all(c < 0.6 for c in other_hold_convictions):
                # Compute TP/SL based on ATR and regime
                price = m.current_price
                atr_pct = m.atr / price if price > 0 else 0.001
                regime_val = regime.value
                if regime_val == "BULL_TREND":
                    tp = round(atr_pct * 2.5, 6)
                    sl = round(atr_pct * 1.0, 6)
                elif regime_val == "BEAR_TREND":
                    tp = round(atr_pct * 1.2, 6)
                    sl = round(atr_pct * 0.8, 6)
                elif regime_val == "CRISIS":
                    tp = round(atr_pct * 1.0, 6)
                    sl = round(atr_pct * 0.5, 6)
                else:   # RANGING, ACCUMULATION, DISTRIBUTION
                    tp = round(atr_pct * 1.5, 6)
                    sl = round(atr_pct * 1.0, 6)

                decision = TradeDecision(
                    action=lone_agent.signal,
                    confidence=lone_agent.conviction,
                    reasoning=self._build_halt_reason(
                        "LONE_ALPHA_OVERRIDE",
                        f"Overriding council consensus based on {lone_agent.agent_name}'s high-conviction alpha signal while peers remain neutral.",
                        f"Alpha Conviction: {lone_agent.conviction:.2f}", m
                    ),
                    riskLevel="MEDIUM",
                    take_profit_pct=tp,
                    stop_loss_pct=sl,
                    market_regime=regime,
                    trade_id=f"lone_{datetime.now().timestamp()}",
                    regime_confidence=self.regime_detector.get_regime_confidence(m, regime),
                    agent_verdicts=verdicts
                )

                # Validate and apply risk engine
                decision = self._strict_validate_decision(decision, regime)
                decision = self.risk_engine.validate_intent(m, decision, req, bayesian_mean)
                if decision.action == "HOLD" and decision.confidence == 0.0:
                    logger.warning("RiskEngine vetoed: %s", decision.reasoning)
                    return decision

                # Position sizing
                base_size = self.position_sizer.size(req.balance_usdc, decision, m, bayesian_mean)
                final_size = base_size * liquidity_penalty
                decision.confidence *= (0.85 + 0.15 * liquidity_penalty)
                size_pct = (final_size / req.balance_usdc) * 100
                risk_pct = (final_size * decision.stop_loss_pct) / req.balance_usdc * 100

                decision.reasoning += (
                    f" | Liq:{liquidity_composite:.2f}"
                    f" (slip:{slippage_score:.2f}, spread:{spread_score:.2f}, obi:{obi:.2f})"
                    f" | Size:{size_pct:.2f}% Risk:{risk_pct:.2f}%"
                )

                trade_id = f"trade_{datetime.now().timestamp():.6f}"
                self._save_to_memory(trade_id, m, regime, decision)
                decision.trade_id = trade_id
                return self._finalize_decision(decision, m, req, liquidity_composite)

        # ── JUDGE (fallback) ──────────────────────────────────────────────────
        decision = await self._run_judge(
            verdict_dicts, agent_weights, m, req, regime, expected_size, execution_plan
        )

        decision = self._strict_validate_decision(decision, regime)
        decision = self.risk_engine.validate_intent(m, decision, req, bayesian_mean)
        if decision.action == "HOLD" and decision.confidence == 0.0:
            if "###" not in decision.reasoning:
                decision.reasoning = f"### RISK VETO ###\n{decision.reasoning}"
            return decision

        # ── POSITION SIZING & FINAL ENRICHMENT ────────────────────────────────
        base_size = self.position_sizer.size(req.balance_usdc, decision, m, bayesian_mean)
        final_size = base_size * liquidity_penalty
        decision.confidence *= (0.85 + 0.15 * liquidity_penalty)

        size_pct = (final_size / req.balance_usdc) * 100
        risk_pct = (final_size * decision.stop_loss_pct) / req.balance_usdc * 100

        decision.reasoning += (
            f" | Liq:{liquidity_composite:.2f}"
            f" (slip:{slippage_score:.2f}, spread:{spread_score:.2f}, obi:{obi:.2f})"
            f" | Size:{size_pct:.2f}% Risk:{risk_pct:.2f}%"
        )

        trade_id = f"trade_{datetime.now().timestamp():.6f}"
        self._save_to_memory(trade_id, m, regime, decision)

        decision.agent_verdicts = verdicts
        decision.market_regime = regime
        decision.trade_id = trade_id
        decision.regime_confidence = self.regime_detector.get_regime_confidence(m, regime)

        return self._finalize_decision(decision, m, req, liquidity_composite)

    async def update_trade_memory(self, feedback: TradeFeedbackRequest) -> bool:
        try:
            existing = self.trade_history.get(ids=[feedback.trade_id])
            if not existing or not existing["documents"]:
                logger.warning("Trade %s not in memory — skipping update", feedback.trade_id)
                return False

            original_context = existing["documents"][0]
            MIN_PROFITABLE_PCT = 0.0005  # 0.05% minimum to count as genuine success
            status = "SUCCESS" if feedback.pnl > MIN_PROFITABLE_PCT else "FAILURE"
            lesson = (
                f"RESULT: {status} | PnL: {feedback.pnl:.2%} | "
                f"Exit: {feedback.exit_reason} | Regime: {feedback.market_regime}\n"
                f"Original: {original_context}"
            )

            self.trade_history.update(
                ids=[feedback.trade_id],
                metadatas=[{
                    "pnl":        feedback.pnl,
                    "exit_reason": feedback.exit_reason,
                    "status":     status,
                    "regime":     feedback.market_regime,
                    "learned_at": datetime.now().isoformat(),
                }],
                documents=[lesson],
            )

            if feedback.agent_verdicts:
                self.perf_tracker.record_outcome(
                    agent_verdicts=feedback.agent_verdicts,
                    actual_profitable=(feedback.pnl > 0),
                    regime=feedback.market_regime,
                )

            logger.info("Memory updated for trade %s (%s)", feedback.trade_id, status)
            return True

        except Exception as e:
            logger.error("Error updating trade memory: %s", e)
            return False

    # ─────────────────────────────────────────────────────────────────────────
    # Private: Agent runner
    # ─────────────────────────────────────────────────────────────────────────

    async def _run_agent(self, agent_name: str, user_prompt: str, regime_context: str) -> str:
        system = AGENT_SYSTEM.format(agent_name=agent_name, regime_context=regime_context)
        try:
            resp = await self.client.chat.completions.create(
                model=self.primary_model,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user",   "content": user_prompt},
                ],
                temperature=0.1,
                max_tokens=512,
                response_format={"type": "json_object"},
            )
            raw = resp.choices[0].message.content
            logger.debug("Agent %s raw output: %s", agent_name, raw[:200])  
            return raw
        except Exception as e:
            raise RuntimeError(f"{agent_name} LLM call failed: {e}") from e

    def _parse_agent_verdict(self, agent_name: str, raw: str) -> AgentVerdict:
        clean = re.sub(r"```(?:json)?|```", "", raw).strip()

        start = clean.find("{")
        if start == -1:
            return self._agent_fallback(agent_name, "No JSON object found", raw)
        clean = clean[start:]

        end = self._find_matching_brace(clean)
        if end != -1:
            clean = clean[: end + 1]

        clean = self._repair_json(clean)

        try:
            data = json.loads(clean)
            raw_conviction = data.get("conviction", 0.0)
            conviction = max(0.0, min(float(raw_conviction if raw_conviction is not None else 0.0), 1.0))
            signal_raw = data.get("signal") or "HOLD"
            signal = str(signal_raw).upper()
            if signal not in ("BUY", "SELL", "HOLD"):
                signal = "HOLD"
            raw_text = data.get("raw_analysis") or ""
            if raw_text.strip().startswith("{"):
                raw_text = f"{signal} signal. Conviction: {conviction:.2f}."
            return AgentVerdict(
                agent_name   = data.get("agent_name") or agent_name,
                signal       = signal,
                conviction   = conviction,
                key_factors  = self._to_str_list(data.get("key_factors")),
                warnings     = self._to_str_list(data.get("warnings")),
                raw_analysis = raw_text or raw[:200],
            )
        except json.JSONDecodeError:
            signal = re.search(r'"?signal"?\s*[=:]\s*"?(\w+)"?', raw, re.I)
            conviction = re.search(r'"?conviction"?\s*[=:]\s*([\d.]+)', raw, re.I)
            return AgentVerdict(
                agent_name   = agent_name,
                signal       = signal.group(1).upper() if signal else "HOLD",
                conviction   = float(conviction.group(1)) if conviction else 0.0,
                key_factors  = [],
                warnings     = ["Partial JSON — field extraction used"],
                raw_analysis = raw[:300],
            )

    def _strict_validate_decision(self, decision: TradeDecision, regime: MarketRegime) -> TradeDecision:
        try:
            # Final Pydantic guard
            return TradeDecision.model_validate(decision.model_dump())
        except ValidationError as e:
            logger.critical("Judge output failed strict validation – FORCED HOLD: %s", e)
            return TradeDecision(
                action="HOLD", confidence=0.0,
                reasoning=f"Strict Pydantic validation failed: {e}",
                riskLevel="CRITICAL",
                take_profit_pct=0.002, stop_loss_pct=0.001,
                market_regime=regime
            )
    def _agent_fallback(self, agent_name: str, reason: str, raw: str) -> AgentVerdict:
        logger.warning("Agent %s parse fallback: %s | raw: %s", agent_name, reason, raw[:80])
        return AgentVerdict(
            agent_name=agent_name, signal="HOLD", conviction=0.0,
            key_factors=[], warnings=[reason],
            raw_analysis=raw[:200],
        )
    
    def _hard_hold(self, reason: str) -> TradeDecision:
        return TradeDecision(
            action="HOLD",
            confidence=0.0,
            reasoning=reason,
            riskLevel="CRITICAL",
            take_profit_pct=0.002,
            stop_loss_pct=0.001,
            market_regime=MarketRegime.RANGING,
        )

    @staticmethod
    def _to_str_list(value) -> list:
        if not value:
            return []
        if isinstance(value, str):
            return [value]
        if not isinstance(value, list):
            return [str(value)]
        result = []
        for item in value:
            if isinstance(item, str):
                result.append(item)
            elif isinstance(item, dict):
                name = item.get("name") or item.get("factor") or item.get("key") or item.get("reason") or ""
                val  = item.get("value") or item.get("val") or item.get("score") or ""
                desc = item.get("description") or item.get("detail") or item.get("text") or ""
                if name and val != "":
                    result.append(f"{name}: {val}")
                elif name:
                    result.append(str(name))
                elif desc:
                    result.append(str(desc))
                else:
                    result.append(", ".join(f"{k}={v}" for k, v in item.items()))
            else:
                result.append(str(item))
        return result

    # ─────────────────────────────────────────────────────────────────────────
    # Private: Judge
    # ─────────────────────────────────────────────────────────────────────────
    async def _run_judge(self, verdict_dicts: List[Dict], weights: Dict, m, req, regime, expected_size, execution_plan: dict):
        judge_prompt = _build_judge_prompt(verdict_dicts, weights, m, req)
        judge_prompt += f"\nEXECUTION_SIM: {json.dumps(execution_plan)}\n"
        judge_prompt += f"\n\nEXPECTED_POSITION_SIZE: {expected_size:.4f} (already calculated by PositionSizer)\n"
        for model_name in [self.reasoning_model, self.fallback_model]:
            try:
                resp = await self.client.chat.completions.create(
                    model=model_name,
                    messages=[{"role": "system", "content": JUDGE_SYSTEM}, {"role": "user", "content": judge_prompt}],
                    temperature=0.0, max_tokens=512, response_format={"type": "json_object"}
                )
                raw = resp.choices[0].message.content
                # archive
                self.llm_archive.add(documents=[raw], metadatas=[{"agent": "Judge", "ts": datetime.now().isoformat()}], ids=[f"judge_{datetime.now().timestamp():.0f}"])
                return self._parse_judge_output(raw, regime)
            except Exception as e:
                logger.warning("Judge %s failed: %s", model_name, e)
        return self._hard_hold("All judge models failed")

    def _parse_all_agents(self, raw_results) -> tuple[List[AgentVerdict], List[Dict]]:
        verdicts = []
        verdict_dicts = []
        agent_names = ["TechnicalAlpha", "MacroSentiment", "OnChainIntel", "RiskAuditor", "DevilsAdvocate", "MicrostructureAlpha"]

        for i, result in enumerate(raw_results):
            name = agent_names[i]
            if isinstance(result, Exception):
                fallback = AgentVerdict(
                    agent_name=name, signal="HOLD", conviction=0.0,
                    key_factors=["Agent error"], warnings=[str(result)],
                    raw_analysis="Agent crashed"
                )
                verdicts.append(fallback)
                verdict_dicts.append(fallback.model_dump())
                continue

            parsed = self._parse_agent_verdict(name, result)
            verdicts.append(parsed)
            verdict_dicts.append(parsed.model_dump())

        return verdicts, verdict_dicts

    def _parse_judge_output(self, raw: str, regime: MarketRegime) -> TradeDecision:
        logger.debug("Judge raw output: %s", raw[:300].replace("\n", "\\n"))

        clean = re.sub(r"```(?:json)?|```", "", raw).strip()

        start = clean.find("{")
        if start == -1:
            logger.warning("Judge: no '{' found — regex extraction fallback")
            return self._extract_fields_from_prose(raw, regime)

        clean = clean[start:]
        end = self._find_matching_brace(clean)
        if end != -1:
            clean = clean[: end + 1]

        clean = self._repair_json(clean)

        try:
            data = json.loads(clean)
            return self._build_trade_decision(data, regime)
        except json.JSONDecodeError as e:
            logger.warning(
                "Judge JSON parse failed after repair: %s\nCleaned: %s",
                e, clean[:300].replace("\n", "\\n"),
            )

        return self._extract_fields_from_prose(raw, regime)

    def _find_matching_brace(self, text: str) -> int:
        depth = 0
        in_string = False
        escape_next = False
        for i, ch in enumerate(text):
            if escape_next:
                escape_next = False
                continue
            if ch == "\\" and in_string:
                escape_next = True
                continue
            if ch == '"':
                in_string = not in_string
                continue
            if in_string:
                continue
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    return i
        return -1

    def _repair_json(self, text: str) -> str:
        text = re.sub(r'//[^\n]*', '', text)
        text = re.sub(r'/\*.*?\*/', '', text, flags=re.DOTALL)
        text = re.sub(r'\bTrue\b',  'true',  text)
        text = re.sub(r'\bFalse\b', 'false', text)
        text = re.sub(r'\bNone\b',  'null',  text)
        text = re.sub(r',\s*([\]}])', r'\1', text)

        def escape_string_contents(m):
            content = m.group(1)
            content = content.replace('\n', '\\n').replace('\r', '\\r').replace('\t', '\\t')
            return '"' + content + '"'
        text = re.sub(r'"((?:[^"\\]|\\.)*)"', escape_string_contents, text, flags=re.DOTALL)

        open_braces = text.count("{") - text.count("}")
        if open_braces > 0:
            text = text.rstrip().rstrip(",") + "}" * open_braces
        return text

    def _extract_fields_from_prose(self, raw: str, regime: MarketRegime) -> TradeDecision:
        logger.warning("Judge: falling back to prose field extraction")

        def find(pattern, default):
            m = re.search(pattern, raw, re.IGNORECASE)
            return m.group(1).strip() if m else default

        action_raw = find(r'"?action"?\s*[=:]\s*"?(\w+)"?', "HOLD").upper()
        action = action_raw if action_raw in ("BUY", "SELL", "HOLD", "CUT_LOSS") else "HOLD"

        try:
            confidence = float(find(r'"?confidence"?\s*[=:]\s*([\d.]+)', "0.0"))
            confidence = max(0.0, min(confidence, 1.0))
        except ValueError:
            confidence = 0.0

        risk_raw = find(r'"?riskLevel"?\s*[=:]\s*"?(\w+)"?', "HIGH").upper()
        risk = risk_raw if risk_raw in ("LOW", "MEDIUM", "HIGH", "CRITICAL") else "HIGH"

        try:
            tp = float(find(r'"?take_profit_pct"?\s*[=:]\s*([\d.]+)', "0.002"))
            tp = max(0.0001, min(tp, 0.10))
        except ValueError:
            tp = 0.002

        try:
            sl = float(find(r'"?stop_loss_pct"?\s*[=:]\s*([\d.]+)', "0.001"))
            sl = max(0.0001, min(sl, 0.05))
        except ValueError:
            sl = 0.001

        reasoning = find(r'"?reasoning"?\s*[=:]\s*"([^"]{10,})"', "Extracted from partial output.")
        logger.info("Prose extraction: action=%s confidence=%.2f risk=%s", action, confidence, risk)
        # R:R guard — prevents Kelly=0 on prose fallback path
        if sl > 0 and tp / sl < 1.5:
            sl = tp / 1.5  # tighten SL to enforce minimum R:R

        return TradeDecision(
            action=action, confidence=confidence,
            reasoning=reasoning, riskLevel=risk,
            take_profit_pct=tp, stop_loss_pct=sl,
            market_regime=regime,
        )

    def _build_trade_decision(self, data: dict, regime: MarketRegime) -> TradeDecision:
        """Builds a validated TradeDecision. Handles deepseek schema artifacts."""

        def unwrap(val, default=None):
            if val is None:
                return default
            if isinstance(val, dict):
                if "_text_field" in val:
                    return unwrap(val["_text_field"], default)
                for k, v in val.items():
                    data.setdefault(k, v)
                for k in val:
                    if k.upper() in ("BUY", "SELL", "HOLD", "CUT_LOSS"):
                        return k.upper()
                return unwrap(val.get("_text_field"), default)
            return val

        def safe_float(val, default: float) -> float:
            v = unwrap(val, default)
            if v is None:
                return default
            if isinstance(v, str):
                m = re.search(r'[\d.]+', v)
                return float(m.group()) if m else default
            try:
                return float(v)
            except (TypeError, ValueError):
                return default

        def safe_str(val, default: str, allowed: list = None) -> str:
            v = unwrap(val, default)
            if v is None:
                return default
            s = str(v).strip().upper()
            if allowed and s not in allowed:
                return default
            return s

        def pct_from_val(val, default: float) -> float:
            """
            BUG 3 FIX: with pre-computed values in the prompt, the model now
            returns the correct decimal directly (e.g. 0.000325).
            Only divide by 100 if the value is clearly a percentage (> 0.5).
            """
            v = unwrap(val, default)
            if v is None:
                return default
            if isinstance(v, (int, float)):
                f = float(v)
                return f / 100.0 if f > 0.5 else f
            if isinstance(v, str):
                m = re.search(r'[\d.]+', v)
                if m:
                    f = float(m.group())
                    return f / 100.0 if f > 0.5 else f
            return default

        action     = safe_str(data.get("action"),    "HOLD", ["BUY","SELL","HOLD","CUT_LOSS"])
        risk       = safe_str(data.get("riskLevel"),  "HIGH", ["LOW","MEDIUM","HIGH","CRITICAL"])
        reasoning  = str(unwrap(data.get("reasoning"), "Council consensus."))
        confidence = max(0.0, min(safe_float(data.get("confidence"), 0.0), 1.0))
        if confidence > 0.98:
            confidence = 0.90

        tp = max(0.0001, min(pct_from_val(data.get("take_profit_pct") or data.get("takeProfitPct"), 0.002), 0.10))
        sl = max(0.0001, min(pct_from_val(data.get("stop_loss_pct")   or data.get("stopLossPct"),   0.001), 0.05))
        if sl >= tp:
            sl = tp * 0.5

        try:
            regime_str = str(unwrap(data.get("market_regime") or data.get("marketRegime"), regime.value)).upper()
            parsed_regime = MarketRegime(regime_str)
        except ValueError:
            parsed_regime = regime

        return TradeDecision(
            action=action, confidence=confidence, reasoning=reasoning,
            riskLevel=risk, take_profit_pct=tp, stop_loss_pct=sl,
            market_regime=parsed_regime,
        )

    # ─────────────────────────────────────────────────────────────────────────
    # Private: RAG Memory
    # ─────────────────────────────────────────────────────────────────────────

    async def _query_trade_memory(self, rsi: float, trend: str, regime: str) -> list:
        try:
            # BUG 6 FIX: removed where={"status": ...} filter which raises an
            # exception on empty ChromaDB collections. The query returns [] naturally.
            results = self.trade_history.query(
                query_texts=[f"RSI:{rsi:.0f} Trend:{trend} Regime:{regime}"],
                n_results=2,
            )
            docs = results.get("documents", [[]])[0]
            # Filter to only closed trades in Python instead of ChromaDB where clause
            return [d for d in docs if "SUCCESS" in d or "FAILURE" in d] or ["No similar history."]
        except Exception:
            return ["Memory initializing..."]

    async def _query_regime_memory(self, regime: str) -> list:
        try:
            results = self.regime_history.query(
                query_texts=[f"Regime: {regime}"],
                n_results=2,
            )
            return results.get("documents", [[]])[0] or ["No regime history."]
        except Exception:
            return ["Regime memory initializing..."]

    def _save_to_memory(self, trade_id: str, m, regime: MarketRegime, decision: TradeDecision):
        try:
            context = (
                f"Regime:{regime.value} Price:{m.current_price:.0f} "
                f"RSI:{m.rsi:.0f} Trend:{m.price_trend} "
                f"Action:{decision.action} Confidence:{decision.confidence:.2f} "
                f"FearGreed:{m.fear_greed_index} OBImbalance:{m.order_book_imbalance:.3f} "
                f"ExchangeFlow:{m.eth_onchain.exchange_net_flow_eth:.0f}"
            )
            self.trade_history.add(
                documents=[context],
                metadatas=[{
                    "timestamp": str(datetime.now()),
                    "pnl":       0.0,
                    "regime":    regime.value,
                    "action":    decision.action,
                    "status":    "OPEN",
                }],
                ids=[trade_id],
            )
        except Exception as e:
            logger.warning("Could not save to trade memory: %s", e)
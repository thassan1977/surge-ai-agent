# app/services/order_book_analyzer.py
"""
Surge-Agent V4 — OrderBookAnalyzer (Elite Grade)
- Prioritizes REAL L2 data (bids/asks) from MarketState
- Falls back to formula-based estimates when Java sends empty lists
- Integrates full-depth slippage estimation for institutional accuracy
- Zero dead code, fully deterministic, production-ready
"""

from app.schemas.market_data import MarketState
import logging

logger = logging.getLogger(__name__)

# Conservative default size used for pre-decision slippage estimate
# (actual trade size is not known yet; this represents a typical small order)
DEFAULT_SLIPPAGE_SIZE_USDC = 500.0


class OrderBookAnalyzer:

    def analyze(self, m: MarketState) -> dict:
        """
        Returns metrics dict used by:
          • AIStrategist.get_decision() (liquidity composite)
          • ExecutionEngine.simulate_execution()
          • RiskEngine (liquidity veto)

        Priority order:
          1. Real L2 data → precise spread + full-depth slippage
          2. Formula fallback (when Java sends empty bids/asks)
        """
        imbalance = getattr(m, "order_book_imbalance", 0.0)
        bids = getattr(m, "bids", []) or []
        asks = getattr(m, "asks", []) or []

        # ── REAL L2 DATA PATH ─────────────────────────────────────────────
        if bids and asks and len(bids[0]) >= 2 and len(asks[0]) >= 2:
            best_bid = bids[0][0]
            best_ask = asks[0][0]
            price = m.current_price if m.current_price > 0 else (best_bid + best_ask) / 2

            # Real spread (fractional)
            raw_spread_dollars = best_ask - best_bid
            spread_fraction = raw_spread_dollars / price if price > 0 else 0.00001

            # Top-5 depth for quick liquidity proxy
            top5_ask_qty = sum(row[1] for row in asks[:5] if len(row) >= 2)
            top5_bid_qty = sum(row[1] for row in bids[:5] if len(row) >= 2)
            thin_side = min(top5_bid_qty, top5_ask_qty)
            fat_side = max(top5_bid_qty, top5_ask_qty)
            depth_ratio = thin_side / fat_side if fat_side > 0 else 0

            # Elite slippage: use full-book walk (more accurate than heuristic)
            # We estimate slippage for a typical small order
            size_in_eth = DEFAULT_SLIPPAGE_SIZE_USDC / price
            
            slippage_fraction = self.estimate_slippage(
                size=size_in_eth, 
                bids=bids, 
                asks=asks, 
                side="BUY"
            )

            liquidity_score = max(0.0, 1.0 - (slippage_fraction * 500))

            logger.debug(
                "L2 REAL | spread=$%.4f (%.6f%%) slippage=%.6f bid5=%.2f ask5=%.2f depth_ratio=%.3f",
                raw_spread_dollars, spread_fraction * 100, slippage_fraction,
                top5_bid_qty, top5_ask_qty, depth_ratio
            )

            return {
                "imbalance":       round(imbalance, 4),
                "spread":          round(spread_fraction, 8),
                "spread_dollars":  round(raw_spread_dollars, 4),
                "best_bid":        round(best_bid, 4),
                "best_ask":        round(best_ask, 4),
                "slippage":        round(slippage_fraction, 8),
                "liquidity_score": round(liquidity_score, 4),
                "source":          "real_l2",
            }

        # ── FORMULA FALLBACK (no L2 data from Java) ───────────────────
        price = getattr(m, "current_price", 0.0) or 1.0
        spread_fraction = max(0.00001, 0.0002 * (1.0 - min(abs(imbalance), 0.9)))
        slippage_fraction = max(0.00001, abs(imbalance) * 0.00015)

        best_bid = price * (1 - spread_fraction / 2)
        best_ask = price * (1 + spread_fraction / 2)
        liquidity_score = max(0.0, 1.0 - (slippage_fraction * 500))

        logger.debug(
            "L2 FALLBACK | spread_frac=%.6f slippage=%.6f imbalance=%.4f",
            spread_fraction, slippage_fraction, imbalance
        )

        return {
            "imbalance":       round(imbalance, 4),
            "spread":          round(spread_fraction, 8),
            "spread_dollars":  round(price * spread_fraction, 4),
            "best_bid":        round(best_bid, 4),
            "best_ask":        round(best_ask, 4),
            "slippage":        round(slippage_fraction, 8),
            "liquidity_score": round(liquidity_score, 4),
            "source":          "estimated",
        }

    def estimate_slippage(self, size: float, bids: list, asks: list, side: str) -> float:
        """Full-book slippage calculator using actual depth — institutional grade."""
        book = asks if side == "BUY" else bids
        if not book:
            return 1.0

        remaining = size
        cost = 0.0
        for row in book:
            if len(row) < 2:
                continue
            price_level, qty = row[0], row[1]
            take = min(qty, remaining)
            cost += take * price_level
            remaining -= take
            if remaining <= 0:
                break

        if remaining > 0:
            return 1.0  # not enough depth

        avg_price = cost / size
        best = book[0][0]
        return abs(avg_price - best) / best if best > 0 else 0.0
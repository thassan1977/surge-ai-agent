# app/services/execution_engine.py
import asyncio

class ExecutionEngine:
    MAX_SPREAD = 0.002
    MAX_SLIPPAGE = 0.002

    def __init__(self, exchange=None):
        self.exchange = exchange

    async def execute(self, symbol, decision, size, ob):
        if decision.action not in ("BUY", "SELL"):
            return {"status": "SKIPPED"}
        if ob["spread"] > self.MAX_SPREAD:
            return {"status": "REJECTED", "reason": "spread"}
        if ob["slippage"] > self.MAX_SLIPPAGE:
            return {"status": "REJECTED", "reason": "slippage"}

        if ob["slippage"] < 0.001:
            return await self._limit(symbol, decision, size, ob)
        else:
            return await self._twap(symbol, decision, size)

    def simulate_execution(self, market_state, ob_metrics: dict) -> dict:
        """Pre-judge simulation - used in get_decision before council runs"""
        slippage = ob_metrics.get("slippage", 0.0)
        spread = ob_metrics.get("spread", 0.0)
        liquidity_score = max(0.0, 1.0 - (slippage * 500))
        return {
            "expected_slippage": slippage,
            "spread": spread,
            "liquidity_score": round(liquidity_score, 3),
            "viable": slippage <= self.MAX_SLIPPAGE and spread <= self.MAX_SPREAD
        }

    async def _limit(self, symbol, decision, size, ob):
        price = ob["best_ask"] if decision.action == "BUY" else ob["best_bid"]
        return await self.exchange.place_limit_order(
            symbol=symbol, side=decision.action, size=size, price=price
        )

    async def _twap(self, symbol, decision, size):
        parts = 5
        chunk = size / parts
        results = []
        for _ in range(parts):
            res = await self.exchange.place_market_order(
                symbol=symbol, side=decision.action, size=chunk
            )
            results.append(res)
            await asyncio.sleep(1)
        return {"status": "FILLED", "method": "TWAP", "fills": results}
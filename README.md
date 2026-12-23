# PalmyraAI: Multi-Agent Trading Council

**Six specialist LLM agents study the market, a judge weighs their views, and fixed risk rules have the final say.**

Built for the AI Trading Agents hackathon on lablab.ai, 2026. It traded ETH/USDC with test funds on the Sepolia network.

One LLM asked "should I buy?" tends to give one confident answer. This project splits the question between specialists, includes an agent whose job is to disagree, and never lets an LLM approve its own trade.

> **The agents advise. The judge decides. The rules can always say no.**

![The AI service analyzing live ETH/USDC prices](docs/python_agent.png)

## How a decision is made

```mermaid
flowchart TD
    A["Market data from the<br/>Java service"] --> B["Detect market type<br/>and check liquidity"]
    B -->|Too risky| H["HOLD"]
    B -->|OK| C["Six agents analyze<br/>at the same time"]
    M[("ChromaDB<br/>past trades")] --> C
    C --> D{"Strong BUY and SELL<br/>views at once?"}
    D -->|Yes| H
    D -->|No| E["Judge combines the views"]
    E --> F{"Fixed risk rules"}
    F -->|Fail| H
    F -->|Pass| G["Decision with stop-loss,<br/>take-profit and reasoning"]
    G -.->|Result when the trade closes| M
```

If exactly one agent has a strong view and the others are neutral, its signal skips the judge. It still has to pass the risk rules.

## The agents

| Agent | Question it answers | What it looks at |
|---|---|---|
| **TechnicalAlpha** | What does the chart say? | RSI, MACD, Bollinger Bands, moving averages, similar past trades |
| **MicrostructureAlpha** | Who is winning in the order book? | Bids, asks, order flow, volume-weighted price |
| **MacroSentiment** | What is the mood? | News, Fear & Greed Index, funding rate |
| **OnChainIntel** | What are large holders doing? | Exchange flows, whale activity, gas prices |
| **RiskAuditor** | Why might this trade hurt us? | Volatility, drawdown, open positions, similar past trades |
| **DevilsAdvocate** | What is everyone missing? | Contradictions in the data |

Each agent returns a signal (`BUY`, `SELL` or `HOLD`), a conviction score, key factors and warnings as JSON. The **judge** then combines all six into one decision.

All agents run on **Llama 3 8B through Ollama**, on your own machine. The judge has a second local model as a fallback.

## Keeping the AI under control

- **Rules run after the LLM.** Plain Python checks can turn any trade into a `HOLD`. They cover confidence, reward against risk, drawdown, volatility, news panic and more.
- **Some trades never reach the LLM.** Poor liquidity or a wide spread stops the process before any model is called.
- **Disagreement means no trade.** Strong `BUY` and `SELL` views at the same time result in `HOLD`.
- **Code sets the numbers.** Stop-loss and take-profit come from market volatility, not from the LLM. Suggested position size is capped at 5% of the balance.
- **Bad output is expected.** Broken JSON is repaired where possible, and every decision is validated with Pydantic. If an agent fails, it counts as a neutral vote.
- **Missing data is stated.** When on-chain data is unavailable, that agent is told to say so instead of guessing.

## Memory

Each trade is saved in ChromaDB with its market conditions. When the trade closes, the result is added. TechnicalAlpha and RiskAuditor then see similar past trades, including whether they won or lost, before giving their next view.

The system also keeps a trust score for each agent in each type of market. Agents that were right gain trust, including those that disagreed with a losing trade. The judge sees these scores, and they affect position size. Older results count for less over time.

## Where it fits

This Python service makes the decisions. A separate Java/Spring Boot service collects market data, calls this API, signs approved trades and sends them to the blockchain.

| Endpoint | Purpose |
|---|---|
| `POST /api/v1/analyze` | Get a decision, including each agent's view when the full council runs |
| `POST /api/v1/trade/feedback` | Report how a trade ended |
| `GET /api/v1/health` | Check that the service is running |

## Try it

You need Python 3.11 and [Ollama](https://ollama.com). The code expects its folder to be called `app`:

```bash
ollama pull llama3:8b

git clone https://github.com/thassan1977/surge-ai-agent.git app
python3.11 -m venv venv
source venv/bin/activate
pip install -r app/requirements.txt

uvicorn app.main:app --port 8000
```

Then open `http://localhost:8000/docs`, or send a sample request:

```bash
curl -X POST http://localhost:8000/api/v1/analyze \
  -H "Content-Type: application/json" \
  -d '{
    "news": "No major news",
    "balanceUsdc": 10000,
    "market": {
      "symbol": "ETH/USDC", "currentPrice": 2200, "vwap": 2195,
      "rsi": 55, "atr": 9, "volatility": 1.2,
      "priceTrend": "UP", "change1h": 0.4,
      "ema50": 2190, "ema100": 2180, "ema200": 2150, "barCount": 200,
      "orderBookImbalance": 0.5, "fearGreedIndex": 50,
      "bids": [[2199.9, 20], [2199.8, 20]],
      "asks": [[2200.0, 15], [2200.1, 15]]
    }
  }'
```

The first request needs internet access, because ChromaDB downloads a small embedding model. After that, everything runs locally.

To run the tests:

```bash
pip install pytest
python -m pytest app/tests
```

To use the optional fallback model, run `ollama pull deepseek-coder`.

## Current limits

- **Trading can stop and not restart.** After at least 20 results in one type of market, average agent trust below 45% blocks new trades there. With no new results, the scores cannot recover without a manual reset.
- **The metrics endpoint is not connected.** `/api/v1/metrics` exists but does not receive trade results.
- **No backtest is published.** There is no evidence here that the strategy is profitable.
- **Tests cover only the trust scores.** The council, judge and risk rules are not tested automatically yet.

## Next steps

1. Add tests for the council, judge and risk rules.
2. Backtest the council against a single LLM and a rules-only strategy.
3. Measure which agents improve decisions, and remove those that do not.
4. Connect the metrics endpoint to real trade results.

## Built with

Python, FastAPI, Pydantic, Ollama, Llama 3 and ChromaDB

---

*A hackathon project for research and learning. It is not financial advice and should not be used with real money.*

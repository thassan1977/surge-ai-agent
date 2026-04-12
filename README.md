# PalmyraAI: Multi-Agent Trading Council (Python Brain)

The AI core of **PalmyraAI**, an autonomous, trustless trading system for the ERC-8004 challenge. This repository houses the "Council of Agents"—a group of specialized LLM-based experts that deliberate on market conditions to produce high-conviction trading signals.

![AI System running](docs/python_agent.png)

## 🚀 Overview

While the Java backend handles market data ingestion and blockchain execution, this Python FastAPI service serves as the system's intelligence. It utilizes **Llama3 (via Ollama)** to process microstructure and macro data, simulating a professional trading desk's deliberation process.

## 🧠 The AI Council

The "Brain" consists of six specialized agents that provide diverse perspectives on every trade:

1. **Technical Analyst:** Focuses on indicators (RSI, MACD, Bollinger Bands, EMA).
2. **Microstructure Expert:** Analyzes Order Book depth, Cumulative Volume Delta (CVD), and bid-ask spreads.
3. **Macro/Sentiment Agent:** Processes news sentiment and fear/greed indices.
4. **On-Chain Analyst:** Monitors whale movements and network-level metrics.
5. **Risk Manager:** Enforces Kelly-based sizing and volatility-adjusted stops.
6. **Devil’s Advocate:** Specifically looks for reasons *not* to take a proposed trade to prevent bias.



## 🛠 Tech Stack

- **Framework:** FastAPI (High-performance Python web framework)
- **LLM Engine:** Ollama (Llama3:8b)
- **Data Science:** NumPy, Pandas, Scikit-learn
- **Vector DB:** ChromaDB (for regime-aware RAG)
- **Communication:** RESTful API (called by Java Orchestrator)

## 📁 Project Structure
```text
├── services/             # main logic 
│   ├── ai_strategist.py  # core ai agent prompts + logic
│   ├── position_sizer.py # position size in USDC based on account risk and market volatility
|   ....
│   ├── risk_engine.py    # Risk engine Deterministic Diagnostic Reasoning (Non-LLM)
│   └── order_book_analyzer.py
├── schemas/              # data market structures
├── api/router            # FastAPI endpoints for analyse and metrics
├── main.py               # Entry point
└── requirements.txt      # Python dependencies

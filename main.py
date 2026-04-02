"""
Surge-Agent V3 — app/main.py
Drop-in replacement for your current main.py.

Adds:
  - metrics_router: exposes /api/v1/metrics, /api/v1/health, /api/v1/agent/metadata
  - Logging configuration
  - CORS (optional — needed if leaderboard dashboard calls this directly)
"""
import logging
import uvicorn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.router.analyze import router as analyze_router
from app.api.router.metrics import router as metrics_router

# ─────────────────────────────────────────────────────────────────────────────
# Logging
# ─────────────────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────────────────────
# App
# ─────────────────────────────────────────────────────────────────────────────
app = FastAPI(
    title="Surge-Agent V3 — Autonomous Trading Brain",
    version="3.0.0",
    description=(
        "5-agent LLM council with market regime detection, "
        "dynamic ATR-based TP/SL, and full ERC-8004 trust layer integration."
    ),
)

# CORS — allows hackathon leaderboard dashboards to query /metrics
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)

# ─────────────────────────────────────────────────────────────────────────────
# Routers
# ─────────────────────────────────────────────────────────────────────────────
app.include_router(analyze_router, prefix="/api/v1")
app.include_router(metrics_router, prefix="/api/v1")


@app.get("/")
async def root():
    return {
        "agent": "SurgeAgent-V3",
        "endpoints": {
            "analyze":  "/api/v1/analyze",
            "feedback": "/api/v1/trade/feedback",
            "metrics":  "/api/v1/metrics",
            "metadata": "/api/v1/agent/metadata",
            "health":   "/api/v1/health",
            "docs":     "/docs",
        }
    }


# ─────────────────────────────────────────────────────────────────────────────
# Run
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    logger.info("Starting Surge-Agent V3 Brain on port 8000")
    uvicorn.run("app.main:app", host="0.0.0.0", port=8000, reload=True)
# app/services/agent_performance.py
"""
Surge-Agent V4 — Bayesian AgentPerformanceTracker (Elite Grade)
Uses Time-Decayed Beta(α,β) posterior for dynamic regime weighting.
"""
import json
import logging
from collections import defaultdict
from typing import Dict, List
import chromadb

logger = logging.getLogger(__name__)

AGENT_NAMES = [
    "TechnicalAlpha", "MacroSentiment", "OnChainIntel",
    "RiskAuditor", "DevilsAdvocate", "MicrostructureAlpha"
]

# Bayesian priors (weakly informative - prevents dividing by zero)
ALPHA_PRIOR = 2.0   
BETA_PRIOR  = 2.0   

# Elite: Memory Decay Rate. 
# Multiplies historical empirical data by 0.98 on each trade. 
# Slowly forgets the distant past to adapt to new market microstructure.
DECAY_RATE = 0.98   

class AgentPerformanceTracker:
    STORAGE_KEY = "agent_performance_stats"
    COUNTS_KEY = "trade_result_counts"

    def __init__(self, chroma_client: chromadb.PersistentClient):
        self.collection = chroma_client.get_or_create_collection("agent_performance")
        self._stats = defaultdict(
            lambda: defaultdict(lambda: {"alpha": ALPHA_PRIOR, "beta": BETA_PRIOR})
        )
        self._result_counts: Dict[str, int] = defaultdict(int)  # closed trades per regime
        self._load()

    def get_weights(self, regime: str) -> Dict[str, float]:
        """Calculates the trust weight (Bayesian Mean) for each agent."""
        weights = {}
        for agent in AGENT_NAMES:
            stats = self._stats[agent][regime]
            # Bayesian Mean = alpha / (alpha + beta)
            weights[agent] = stats['alpha'] / (stats['alpha'] + stats['beta'])
        return weights

    def get_council_confidence(self, regime: str) -> float:
        """
        Elite Addition: Returns the average reliability of the entire council.
        Used by the PositionSizer to scale risk up/down via Kelly Criterion.
        """
        weights = self.get_weights(regime)
        if not weights:
            return 0.5
        return sum(weights.values()) / len(weights)

    def get_result_count(self, regime: str) -> int:
        """Number of closed trades learned from in this regime."""
        return self._result_counts.get(regime, 0)

    def record_outcome(self, agent_verdicts: List[Dict], trade_action: str, actual_profitable: bool, regime: str):
        """
        Evaluates agents based on their specific signal vs the actual trade outcome.
        """
        if not agent_verdicts or not trade_action:
            return

        self._result_counts[regime] += 1

        for verdict in agent_verdicts:
            agent_name = verdict.get("agent_name") or verdict.get("agentName", "")
            agent_signal = (verdict.get("signal") or "HOLD").upper()

            if agent_name not in AGENT_NAMES:
                continue

            # 1. Fetch current stats
            rec = self._stats[agent_name][regime]

            # 2. ELITE: Apply Time Decay to Empirical Data (Protecting Priors)
            # We strip the priors, decay the actual trade history, and add priors back.
            emp_alpha = rec["alpha"] - ALPHA_PRIOR
            emp_beta  = rec["beta"] - BETA_PRIOR
            
            rec["alpha"] = ALPHA_PRIOR + (emp_alpha * DECAY_RATE)
            rec["beta"]  = BETA_PRIOR  + (emp_beta * DECAY_RATE)

            # 3. Skip neutral agents (they didn't take a risk, no reward/penalty)
            if agent_signal == "HOLD":
                continue

            # 4. ELITE: The Dissent Reward Logic
            agent_was_correct = False
            
            if agent_signal == trade_action and actual_profitable:
                # Agent agreed with the trade, and the trade won.
                agent_was_correct = True
            elif agent_signal != trade_action and not actual_profitable:
                # Agent disagreed with the trade, and the trade lost. 
                # The agent was mathematically correct to dissent!
                agent_was_correct = True
            
            # 5. Correct Bayesian Update
            if agent_was_correct:
                rec["alpha"] += 1.0  # Success
            else:
                rec["beta"] += 1.0   # Failure

            logger.debug(f"Bayesian update: {agent_name}@{regime} α={rec['alpha']:.2f} β={rec['beta']:.2f}")
            
        self._persist()

    def get_summary(self) -> Dict:
        """Returns clean dict for logs/UI."""
        summary = {}
        for agent, regime_data in self._stats.items():
            summary[agent] = {}
            for regime, rec in regime_data.items():
                alpha, beta = rec["alpha"], rec["beta"]
                win_rate = alpha / (alpha + beta)
                
                # Reverse math to find approximate decayed trade count
                approx_trades = (alpha - ALPHA_PRIOR) + (beta - BETA_PRIOR)
                
                summary[agent][regime] = {
                    "win_rate": round(win_rate, 3),
                    "approx_active_trades": round(approx_trades, 1),
                    "alpha": round(alpha, 2),
                    "beta": round(beta, 2)
                }
        return summary

    def _persist(self):
        try:
            payload = json.dumps({agent: dict(regime_data) for agent, regime_data in self._stats.items()})
            # upsert, because update() silently ignores an id that does not exist yet
            self.collection.upsert(
                ids=[self.STORAGE_KEY, self.COUNTS_KEY],
                documents=[payload, json.dumps(self._result_counts)],
            )
        except Exception as e:
            logger.warning("Persist failed: %s", e)

    def _load(self):
        try:
            result = self.collection.get(ids=[self.STORAGE_KEY])
            if result and result["documents"]:
                raw = json.loads(result["documents"][0])
                for agent, regime_data in raw.items():
                    self._stats[agent] = defaultdict(
                        lambda: {"alpha": ALPHA_PRIOR, "beta": BETA_PRIOR},
                        {k: v for k, v in regime_data.items()}
                    )
                logger.info("Loaded Bayesian stats for %d agents", len(raw))

            counts = self.collection.get(ids=[self.COUNTS_KEY])
            if counts and counts["documents"]:
                self._result_counts.update(json.loads(counts["documents"][0]))
        except Exception:
            logger.info("Starting fresh Bayesian tracker")